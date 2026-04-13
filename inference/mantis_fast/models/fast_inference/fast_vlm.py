from __future__ import annotations

import torch
from typing import Optional


class FastVLMWrapper:
    """Wraps VLM backbone(Qwen3-VL) with CUDA Graph for the decoder."""

    def __init__(
        self,
        mllm_backbone,
        action_layer_count: Optional[int] = None,
        action_token_count: Optional[int] = None,
        boi_token_id: Optional[int] = None,
        eoi_token_id: Optional[int] = None,
    ):
        self.backbone = mllm_backbone
        self.qwen_model = mllm_backbone.model           
        self.lang = self.qwen_model.language_model      

        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._calibrated = False
        self._num_decoder_layers = len(self.lang.layers)
        self._tracked_hs_count = action_layer_count or self._num_decoder_layers
        self._tracked_layer_start = max(
            0, self._num_decoder_layers - self._tracked_hs_count
        )
        self._action_token_count = action_token_count
        self._action_boi_token_id = boi_token_id
        self._action_eoi_token_id = eoi_token_id
        self._action_token_offsets: Optional[torch.Tensor] = None

        # --- cached static decoder inputs (set during calibration) ---
        self._s_causal_mask = None
        self._s_text_pos: Optional[torch.Tensor] = None
        self._s_cache_position: Optional[torch.Tensor] = None
        self._s_pos_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        self._s_visual_pos_masks: Optional[torch.Tensor] = None
        self._s_deepstack_embeds: Optional[list[torch.Tensor]] = None

        # --- graph I/O buffers (fixed addresses) ---
        self._buf_in: Optional[torch.Tensor] = None             
        self._buf_action_hs: list[torch.Tensor] = []             
        self._buf_out: Optional[torch.Tensor] = None             

        # deepstack scratch (avoids .clone() inside graph)
        self._ds_scratch: Optional[torch.Tensor] = None
        self._ds_patched = False

    def _graph_shape_matches(self, inputs_embeds: torch.Tensor) -> bool:
        return self._buf_in is not None and tuple(self._buf_in.shape) == tuple(inputs_embeds.shape)


    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor],
        image_grid_thw: Optional[torch.Tensor],
        attention_mask: torch.Tensor,
        output_hidden_states: bool = True,
    ):
        if not self._calibrated:
            return self._calibrate(
                input_ids, pixel_values, image_grid_thw,
                attention_mask, output_hidden_states,
            )

        inputs_embeds = self._vis_encoder(input_ids, pixel_values, image_grid_thw)
        if not self._graph_shape_matches(inputs_embeds):
            return self._calibrate(
                input_ids, pixel_values, image_grid_thw,
                attention_mask, output_hidden_states,
            )
        self._buf_in.copy_(inputs_embeds)
        self._graph.replay()
        return self._make_output(output_hidden_states)

    # vision encoder + embedding merge (eager mode)
    def _vis_encoder(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor],
        image_grid_thw: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Run vision encoder + embed merge, also updates deepstack buffers."""
        m = self.qwen_model
        inputs_embeds = m.get_input_embeddings()(input_ids)

        if pixel_values is not None:
            img_embs, ds_embeds = m.get_image_features(pixel_values, image_grid_thw)
            img_embs_cat = torch.cat(img_embs, dim=0).to(
                inputs_embeds.device, inputs_embeds.dtype,
            )
            img_mask, _ = m.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds,
                image_features=img_embs_cat,
            )
            inputs_embeds = inputs_embeds.masked_scatter(img_mask, img_embs_cat)

            # Update deepstack embed buffers so graph replays use fresh features
            if self._calibrated and self._s_deepstack_embeds is not None:
                for i, buf in enumerate(self._s_deepstack_embeds):
                    if i < len(ds_embeds):
                        buf.copy_(ds_embeds[i])

        return inputs_embeds


    # Calibration (precompute static decoder quantities)
    def _calibrate(
        self, input_ids, pixel_values, image_grid_thw, attention_mask,
        output_hidden_states,
    ):
        # 1. Run real eager forward to obtain ground-truth output
        eager_out = self.backbone(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
            output_hidden_states=output_hidden_states,
        )

        # 2. Compute Phase A
        inputs_embeds = self._vis_encoder(input_ids, pixel_values, image_grid_thw)

        # 3. Pre-compute and cache all static decoder quantities
        self._precompute_statics(
            input_ids, inputs_embeds, image_grid_thw, attention_mask,
            pixel_values,
        )

        # 4. Build CUDA Graph
        self._build_graph(inputs_embeds)

        self._calibrated = True
        return eager_out

    def _precompute_statics(
        self, input_ids, inputs_embeds, image_grid_thw, attention_mask,
        pixel_values,
    ):
        m = self.qwen_model
        lang = self.lang

        # --- RoPE position_ids ---
        pos_ids, rope_deltas = m.get_rope_index(
            input_ids, image_grid_thw, None, attention_mask=attention_mask,
        )
        m.rope_deltas = rope_deltas

        if pos_ids.ndim == 3 and pos_ids.shape[0] == 4:
            self._s_text_pos = pos_ids[0].contiguous()
            rope_pos = pos_ids[1:]
        else:
            self._s_text_pos = pos_ids[0].contiguous()
            rope_pos = pos_ids

        # --- cache_position ---
        seq_len = inputs_embeds.shape[1]
        self._s_cache_position = torch.arange(seq_len, device=inputs_embeds.device)

        # --- causal mask (must use SDPA, not FA2, for graph compatibility) ---
        # FA2's _flash_attention_forward has CPU-GPU syncs (e.g. _is_packed_sequence)
        lang.config._attn_implementation = "sdpa"

        from transformers.masking_utils import create_causal_mask
        self._s_causal_mask = create_causal_mask(
            config=lang.config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=self._s_cache_position,
            past_key_values=None,
            position_ids=self._s_text_pos,
        )

        # --- position embeddings (RoPE cos/sin) ---
        self._s_pos_embeddings = lang.rotary_emb(inputs_embeds, rope_pos)

        # --- deepstack visual masks + embeds ---
        self._s_visual_pos_masks = None
        self._s_deepstack_embeds = None
        if pixel_values is not None:
            _, ds_embeds = m.get_image_features(pixel_values, image_grid_thw)
            vis_mask = (input_ids == m.config.image_token_id)
            self._s_visual_pos_masks = vis_mask
            # Clone to own the memory — these become graph-captured static buffers
            self._s_deepstack_embeds = [e.clone().contiguous() for e in ds_embeds]

    # CUDA Graph build
    def _build_graph(self, sample_embeds: torch.Tensor):
        B, S, D = sample_embeds.shape
        dev = sample_embeds.device
        dt = sample_embeds.dtype
        nl = self._num_decoder_layers

        # allocate fixed-address buffers
        self._buf_in = sample_embeds.clone()
        self._buf_action_hs = [
            torch.empty(B, S, D, dtype=dt, device=dev)
            for _ in range(self._tracked_hs_count)
        ]
        self._buf_out = torch.empty(B, S, D, dtype=dt, device=dev)
        if self._action_token_count is not None:
            self._action_token_offsets = torch.arange(
                self._action_token_count, device=dev, dtype=torch.long,
            )

        # deepstack: convert boolean mask → flat int indices (graph-safe)
        if self._s_visual_pos_masks is not None:
            flat_idx = self._s_visual_pos_masks.view(-1).nonzero(as_tuple=False).squeeze(1)
            self._ds_flat_idx = flat_idx.contiguous()
            n_vis = flat_idx.shape[0]
            self._ds_scratch = torch.empty(n_vis, D, dtype=dt, device=dev)
            self._deepstack()

        # warmup
        for _ in range(3):
            self._decoder_pass()

        # capture
        self._graph = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            self._graph.capture_begin()
            self._decoder_pass()
            self._graph.capture_end()

    def _deepstack(self):
        """Replace _deepstack_process with index_select/index_copy_ (graph-safe)."""
        if self._ds_patched:
            return
        scratch = self._ds_scratch
        flat_idx = self._ds_flat_idx
        lang = self.lang

        def _safe_deepstack(hidden_states, visual_pos_masks, visual_embeds):
            visual_embeds = visual_embeds.to(hidden_states.device, hidden_states.dtype)
            flat = hidden_states.view(-1, hidden_states.shape[-1])
            # read selected rows into scratch
            torch.index_select(flat, 0, flat_idx, out=scratch)
            scratch.add_(visual_embeds)
            # write back
            flat.index_copy_(0, flat_idx, scratch)
            return hidden_states

        lang._deepstack_process = _safe_deepstack
        self._ds_patched = True

    def _decoder_pass(self):
        """One full LLM decoder forward — purely on static buffers."""
        lang = self.lang
        hs = self._buf_in

        for li, layer in enumerate(lang.layers):
            hs = layer(
                hs,
                attention_mask=self._s_causal_mask,
                position_ids=self._s_text_pos,
                past_key_values=None,
                cache_position=self._s_cache_position,
                position_embeddings=self._s_pos_embeddings,
            )

            if (self._s_deepstack_embeds is not None
                    and li < len(self._s_deepstack_embeds)):
                hs = lang._deepstack_process(
                    hs, self._s_visual_pos_masks,
                    self._s_deepstack_embeds[li],
                )

            if li >= self._tracked_layer_start:
                self._buf_action_hs[li - self._tracked_layer_start].copy_(hs)

        hs = lang.norm(hs)
        self._buf_out.copy_(hs)

    # Output construction
    def _make_output(self, output_hidden_states: bool):
        """Build output mimicking Qwen3VLCausalLMOutputWithPast."""
        hs_tuple = None
        if output_hidden_states:
            hs_list = []
            if self._tracked_layer_start == 0 and self._buf_in is not None:
                # HF returns inputs_embeds as hidden_states[0].
                hs_list.append(self._buf_in.clone())
            hs_list.extend(b.clone() for b in self._buf_action_hs)
            hs_tuple = tuple(hs_list)

        return _GraphOutput(
            last_hidden_state=self._buf_out.clone(),
            hidden_states=hs_tuple,
            rope_deltas=self.qwen_model.rope_deltas,
        )

    def _extract_action_hidden_states(
        self,
        input_ids: torch.Tensor,
        hidden_states: list[torch.Tensor] | tuple[torch.Tensor, ...],
    ) -> list[torch.Tensor]:
        """Extract the metaquery span directly from tracked tail layers."""
        if self._action_token_count is None:
            raise RuntimeError("Action token count is required for fast action extraction.")
        if self._action_boi_token_id is None or self._action_eoi_token_id is None:
            raise RuntimeError("BOI/EOI token ids are required for fast action extraction.")

        batch_size = input_ids.shape[0]
        boi_pos = torch.where(input_ids == self._action_boi_token_id)[1]
        eoi_pos = torch.where(input_ids == self._action_eoi_token_id)[1]
        if boi_pos.numel() != batch_size or eoi_pos.numel() != batch_size:
            raise RuntimeError("Each sample must contain exactly one BOI/EOI pair.")

        token_offsets = self._action_token_offsets
        if token_offsets is None or token_offsets.device != input_ids.device:
            token_offsets = torch.arange(
                self._action_token_count, device=input_ids.device, dtype=torch.long,
            )
            self._action_token_offsets = token_offsets

        token_idx = boi_pos[:, None] + 1 + token_offsets[None, :]
        hidden_dim = hidden_states[0].shape[-1]
        gather_idx = token_idx.unsqueeze(-1).expand(-1, -1, hidden_dim)
        return [layer.gather(1, gather_idx) for layer in hidden_states]

    @torch.no_grad()
    def forward_action_hidden_states(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor],
        image_grid_thw: Optional[torch.Tensor],
        attention_mask: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Replay the decoder graph and directly return action prompt embeds."""
        if not self._calibrated:
            eager_out = self._calibrate(
                input_ids, pixel_values, image_grid_thw,
                attention_mask, output_hidden_states=True,
            )
            tracked_hs = eager_out.hidden_states[-self._tracked_hs_count:]
            return self._extract_action_hidden_states(input_ids, tracked_hs)

        inputs_embeds = self._vis_encoder(input_ids, pixel_values, image_grid_thw)
        if not self._graph_shape_matches(inputs_embeds):
            eager_out = self._calibrate(
                input_ids, pixel_values, image_grid_thw,
                attention_mask, output_hidden_states=True,
            )
            tracked_hs = eager_out.hidden_states[-self._tracked_hs_count:]
            return self._extract_action_hidden_states(input_ids, tracked_hs)
        self._buf_in.copy_(inputs_embeds)
        self._graph.replay()
        return self._extract_action_hidden_states(input_ids, self._buf_action_hs)


class _GraphOutput:
    """Lightweight output container compatible with downstream code."""
    __slots__ = (
        "last_hidden_state", "hidden_states", "past_key_values",
        "rope_deltas", "loss", "logits", "attentions",
    )

    def __init__(self, last_hidden_state, hidden_states, rope_deltas):
        self.last_hidden_state = last_hidden_state
        self.hidden_states = hidden_states
        self.past_key_values = None
        self.rope_deltas = rope_deltas
        self.loss = None
        self.logits = None
        self.attentions = None
