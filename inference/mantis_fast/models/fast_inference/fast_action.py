import math
from typing import List, Optional

import torch
import torch.nn.functional as F

from .triton_ops import (
    ada_layer_norm,
    ff_gelu,
    fused_position_embedding_add_inplace,
    layer_norm_triton,
    mha_cross_kv_cached,
    mha_self as mha_self_fn,
)


def _sinusoidal_pos_encoding(timesteps: torch.Tensor, embedding_dim: int) -> torch.Tensor:
    """Sinusoidal positional encoding. timesteps: (B, T) -> (B, T, D)."""
    timesteps = timesteps.float()
    half_dim = embedding_dim // 2
    exponent = -torch.arange(half_dim, dtype=torch.float, device=timesteps.device) * (
        math.log(10000.0) / half_dim
    )
    freqs = timesteps.unsqueeze(-1) * exponent.exp()
    return torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=-1)


def _timestep_embedding(timesteps: torch.Tensor, channels: int = 256) -> torch.Tensor:
    """Sinusoidal timestep embedding (diffusers-compatible, flip_sin_to_cos=True)."""
    half_dim = channels // 2
    exponent = -math.log(10000) * torch.arange(
        half_dim, dtype=torch.float32, device=timesteps.device
    ) / (half_dim - 1)
    emb = timesteps[:, None].float() * exponent[None, :].exp()
    return torch.cat([torch.cos(emb), torch.sin(emb)], dim=-1)


def _action_encode_with_cached_time(
    actions, tau_emb, W1_w, W1_b, W2_w, W2_b, W3_w, W3_b,
):
    """ActionEncoder variant using a precomputed sinusoidal timestep embedding."""
    a_emb = F.linear(actions, W1_w, W1_b)
    x = torch.cat([a_emb, tau_emb], dim=-1)
    x = F.silu(F.linear(x, W2_w, W2_b))
    return F.linear(x, W3_w, W3_b)


def _layer_norm_fast(
    x: torch.Tensor,
    dim: int,
    w: Optional[torch.Tensor],
    b: Optional[torch.Tensor],
) -> torch.Tensor:
    """Use Triton LN when affine params exist, otherwise fall back to PyTorch."""
    if w is not None and b is not None:
        return layer_norm_triton(x, w, b)
    return F.layer_norm(x, [dim], w, b)


class MantisInferenceActionHead:
    def __init__(
        self,
        weights: dict,
        config: dict,
    ):
        self.weights = weights
        self.cfg = config
        self.graph: Optional[torch.cuda.CUDAGraph] = None
        self._step_action_time_emb: Optional[torch.Tensor] = None
        self._step_ada_scale: Optional[torch.Tensor] = None
        self._step_ada_shift: Optional[torch.Tensor] = None

    @classmethod
    def from_action_head(cls, head) -> "MantisInferenceActionHead":
        """Extract weights from a trained LayerwiseFlowmatchingActionHead."""
        cfg = {
            "action_dim": head.action_dim,
            "action_horizon": head.action_horizon,
            "num_inference_timesteps": head.num_inference_timesteps,
            "input_embedding_dim": head.input_embedding_dim,
            "num_timestep_buckets": head.config.num_timestep_buckets,
            "add_pos_embed": head.config.add_pos_embed,
            "max_state_dim": head.config.max_state_dim,
        }

        dit = head.model
        blocks = dit.transformer_blocks
        nl = len(blocks)
        dit_dim = dit.inner_dim
        dit_nh = dit.config.num_attention_heads
        dit_hd = dit.attention_head_dim
        dit_ff = dit_dim * 4
        interleave = dit.config.interleave_self_attention

        cfg["dit_nl"] = nl
        cfg["dit_nh"] = dit_nh
        cfg["dit_hd"] = dit_hd
        cfg["dit_dim"] = dit_dim
        cfg["dit_ff"] = dit_ff
        cfg["interleave"] = interleave
        cfg["num_cross_layers"] = sum(
            0 if (i % 2 == 1 and interleave) else 1 for i in range(nl)
        )

        norm_type = blocks[0].norm_type
        cfg["norm_type"] = norm_type

        self_indices = [i for i in range(nl) if i % 2 == 1 and interleave]
        cross_indices = [i for i in range(nl) if not (i % 2 == 1 and interleave)]

        def _to(t):
            return t.detach().to(device="cuda", dtype=torch.bfloat16).contiguous()


        w = {}

        ae = head.action_encoder
        w["ae_W1_w"] = _to(ae.layer1.weight)
        w["ae_W1_b"] = _to(ae.layer1.bias)
        w["ae_W2_w"] = _to(ae.layer2.weight)
        w["ae_W2_b"] = _to(ae.layer2.bias)
        w["ae_W3_w"] = _to(ae.layer3.weight)
        w["ae_W3_b"] = _to(ae.layer3.bias)

        if head.state_encoder is not None:
            se = head.state_encoder
            w["se_W1_w"] = _to(se.layer1.weight)
            w["se_W1_b"] = _to(se.layer1.bias)
            w["se_W2_w"] = _to(se.layer2.weight)
            w["se_W2_b"] = _to(se.layer2.bias)

        ad = head.action_decoder
        w["ad_W1_w"] = _to(ad.layer1.weight)
        w["ad_W1_b"] = _to(ad.layer1.bias)
        w["ad_W2_w"] = _to(ad.layer2.weight)
        w["ad_W2_b"] = _to(ad.layer2.bias)

        if cfg["add_pos_embed"]:
            w["pos_emb_w"] = _to(head.position_embedding.weight)

        te = dit.timestep_encoder
        w["te_linear1_w"] = _to(te.timestep_embedder.linear_1.weight)
        w["te_linear1_b"] = _to(te.timestep_embedder.linear_1.bias)
        w["te_linear2_w"] = _to(te.timestep_embedder.linear_2.weight)
        w["te_linear2_b"] = _to(te.timestep_embedder.linear_2.bias)

        # norm1: AdaLayerNorm (has .linear) or nn.LayerNorm (has .weight/.bias)
        if norm_type == "ada_norm":
            w["dit_norm1_w"] = torch.stack([_to(blocks[i].norm1.linear.weight) for i in range(nl)])
            w["dit_norm1_b"] = torch.stack([_to(blocks[i].norm1.linear.bias) for i in range(nl)])
        else:
            norm1_has_affine = blocks[0].norm1.weight is not None
            cfg["norm1_has_affine"] = norm1_has_affine
            if norm1_has_affine:
                w["dit_norm1_w"] = torch.stack([_to(blocks[i].norm1.weight) for i in range(nl)])
                w["dit_norm1_b"] = torch.stack([_to(blocks[i].norm1.bias) for i in range(nl)])

        # Self-attention blocks: merged QKV
        if self_indices:
            w["dit_self_qkv_w"] = torch.stack([
                torch.cat([_to(blocks[i].attn1.to_q.weight), _to(blocks[i].attn1.to_k.weight), _to(blocks[i].attn1.to_v.weight)], dim=0)
                for i in self_indices
            ])
            w["dit_self_qkv_b"] = torch.stack([
                torch.cat([_to(blocks[i].attn1.to_q.bias), _to(blocks[i].attn1.to_k.bias), _to(blocks[i].attn1.to_v.bias)], dim=0)
                for i in self_indices
            ])

        # Cross-attention blocks: Q separate, KV merged
        w["dit_cross_q_w"] = torch.stack([_to(blocks[i].attn1.to_q.weight) for i in cross_indices])
        w["dit_cross_q_b"] = torch.stack([_to(blocks[i].attn1.to_q.bias) for i in cross_indices])
        w["dit_cross_kv_w"] = torch.stack([
            torch.cat([_to(blocks[i].attn1.to_k.weight), _to(blocks[i].attn1.to_v.weight)], dim=0)
            for i in cross_indices
        ])
        w["dit_cross_kv_b"] = torch.stack([
            torch.cat([_to(blocks[i].attn1.to_k.bias), _to(blocks[i].attn1.to_v.bias)], dim=0)
            for i in cross_indices
        ])

        # Attention output projection (all blocks)
        w["dit_attn_out_w"] = torch.stack([_to(blocks[i].attn1.to_out[0].weight) for i in range(nl)])
        w["dit_attn_out_b"] = torch.stack([_to(blocks[i].attn1.to_out[0].bias) for i in range(nl)])

        # norm3 (LayerNorm before FFN, all blocks)
        # norm_elementwise_affine may be False, in which case weight/bias are None
        norm3_has_affine = blocks[0].norm3.weight is not None
        cfg["norm3_has_affine"] = norm3_has_affine
        if norm3_has_affine:
            w["dit_norm3_w"] = torch.stack([_to(blocks[i].norm3.weight) for i in range(nl)])
            w["dit_norm3_b"] = torch.stack([_to(blocks[i].norm3.bias) for i in range(nl)])

        # FFN: net[0].proj (Linear, up), net[2] (Linear, down)
        w["dit_ff_up_w_T"] = torch.stack([
            _to(blocks[i].ff.net[0].proj.weight).t().contiguous() for i in range(nl)
        ])
        w["dit_ff_up_b"] = torch.stack([_to(blocks[i].ff.net[0].proj.bias) for i in range(nl)])
        w["dit_ff_down_w"] = torch.stack([_to(blocks[i].ff.net[2].weight) for i in range(nl)])
        w["dit_ff_down_b"] = torch.stack([_to(blocks[i].ff.net[2].bias) for i in range(nl)])

        # --- norm_out ---
        norm_out_has_affine = dit.norm_out.weight is not None
        cfg["norm_out_has_affine"] = norm_out_has_affine
        if norm_out_has_affine:
            w["norm_out_w"] = _to(dit.norm_out.weight)
            w["norm_out_b"] = _to(dit.norm_out.bias)

        return cls(weights=w, config=cfg)


    def _compute_kv_cache(self, vl_embs_list: List[torch.Tensor]):
        """Pre-compute K/V for all cross-attention layers in a batched pass."""
        c = self.cfg
        w = self.weights
        if c["num_cross_layers"] == 0:
            return None, None

        cross_inputs = torch.stack(
            [
                vl_embs_list[i]
                for i in range(c["dit_nl"])
                if not (i % 2 == 1 and c["interleave"])
            ],
            dim=0,
        )
        kv = torch.einsum(
            "lbsi,loi->lbso", cross_inputs, w["dit_cross_kv_w"],
        )
        kv = kv + w["dit_cross_kv_b"][:, None, None, :]
        hdim = c["dit_nh"] * c["dit_hd"]
        k, v = kv.split([hdim, hdim], dim=-1)
        k = k.view(
            c["num_cross_layers"], cross_inputs.shape[1], cross_inputs.shape[2],
            c["dit_nh"], c["dit_hd"],
        ).permute(0, 1, 3, 2, 4).contiguous()
        v = v.view(
            c["num_cross_layers"], cross_inputs.shape[1], cross_inputs.shape[2],
            c["dit_nh"], c["dit_hd"],
        ).permute(0, 1, 3, 2, 4).contiguous()
        return k, v

    def _init_buffers(self, kv_cache_k, kv_cache_v, state_features=None):
        c = self.cfg
        self.buffers = {
            "actions": torch.empty(
                1, c["action_horizon"], c["action_dim"],
                dtype=torch.bfloat16, device="cuda",
            ),
        }
        if kv_cache_k is not None:
            self.buffers["kv_cache_k_cross"] = torch.empty_like(kv_cache_k)
            self.buffers["kv_cache_v_cross"] = torch.empty_like(kv_cache_v)

        if state_features is not None:
            self.buffers["state_features"] = torch.empty_like(state_features)
            self.buffers["sa_embs"] = torch.empty(
                1,
                state_features.shape[1] + c["action_horizon"],
                c["input_embedding_dim"],
                dtype=state_features.dtype,
                device=state_features.device,
            )

    def _precompute_step_constants(self):
        """Cache timestep-dependent constants once to shrink graph replay work."""
        c = self.cfg
        w = self.weights
        device = self.buffers["actions"].device
        dtype = self.buffers["actions"].dtype

        timesteps = torch.tensor(
            [
                int((t / float(c["num_inference_timesteps"])) * c["num_timestep_buckets"])
                for t in range(c["num_inference_timesteps"])
            ],
            device=device,
            dtype=torch.long,
        )
        expanded_timesteps = timesteps[:, None].expand(-1, c["action_horizon"])
        self._step_action_time_emb = _sinusoidal_pos_encoding(
            expanded_timesteps, c["input_embedding_dim"],
        ).to(dtype=dtype).contiguous()

        if c["norm_type"] == "ada_norm":
            temb = _timestep_embedding(timesteps).to(dtype=dtype)
            temb = F.silu(F.linear(temb, w["te_linear1_w"], w["te_linear1_b"]))
            temb = F.linear(temb, w["te_linear2_w"], w["te_linear2_b"])
            ada_scale = []
            ada_shift = []
            temb_silu = F.silu(temb)
            for i in range(c["dit_nl"]):
                ada = F.linear(temb_silu, w["dit_norm1_w"][i], w["dit_norm1_b"][i])
                scale, shift = ada.chunk(2, dim=1)
                ada_scale.append(scale)
                ada_shift.append(shift)
            self._step_ada_scale = torch.stack(ada_scale, dim=1).contiguous()
            self._step_ada_shift = torch.stack(ada_shift, dim=1).contiguous()
        else:
            self._step_ada_scale = None
            self._step_ada_shift = None

    def _record_run(self):
        """The full denoising loop — written purely functionally for graph capture."""
        c = self.cfg
        w = self.weights
        b = self.buffers

        dt = 1.0 / c["num_inference_timesteps"]
        actions = b["actions"]

        for t in range(c["num_inference_timesteps"]):
            action_features = _action_encode_with_cached_time(
                actions, self._step_action_time_emb[t:t + 1],
                w["ae_W1_w"], w["ae_W1_b"],
                w["ae_W2_w"], w["ae_W2_b"],
                w["ae_W3_w"], w["ae_W3_b"],
            )

            if c["add_pos_embed"]:
                action_features = fused_position_embedding_add_inplace(
                    action_features, w["pos_emb_w"],
                )

            if c["max_state_dim"] and "state_features" in b:
                state_len = b["state_features"].shape[1]
                b["sa_embs"][:, :state_len].copy_(b["state_features"])
                b["sa_embs"][:, state_len:].copy_(action_features)
                hidden_states = b["sa_embs"]
            else:
                hidden_states = action_features
            cross_idx, self_idx = 0, 0

            use_ada_norm = c["norm_type"] == "ada_norm"

            for i in range(c["dit_nl"]):
                is_self = (i % 2 == 1 and c["interleave"])
                norm3_w = w["dit_norm3_w"][i] if c["norm3_has_affine"] else None
                norm3_b = w["dit_norm3_b"][i] if c["norm3_has_affine"] else None

                if use_ada_norm:
                    h = ada_layer_norm(
                        hidden_states,
                        self._step_ada_scale[t, i:i + 1],
                        self._step_ada_shift[t, i:i + 1],
                    )
                else:
                    n1_w = w["dit_norm1_w"][i] if c.get("norm1_has_affine") else None
                    n1_b = w["dit_norm1_b"][i] if c.get("norm1_has_affine") else None
                    h = _layer_norm_fast(hidden_states, c["dit_dim"], n1_w, n1_b)

                if is_self:
                    hidden_states = (
                        mha_self_fn(
                            h, w["dit_self_qkv_w"][self_idx], w["dit_self_qkv_b"][self_idx],
                            w["dit_attn_out_w"][i], w["dit_attn_out_b"][i],
                            c["dit_nh"], c["dit_hd"],
                        ) + hidden_states
                    )
                    h = _layer_norm_fast(hidden_states, c["dit_dim"], norm3_w, norm3_b)
                    hidden_states = (
                        ff_gelu(
                            h, w["dit_ff_up_w_T"][i], w["dit_ff_up_b"][i],
                            w["dit_ff_down_w"][i], w["dit_ff_down_b"][i],
                            c["dit_dim"], c["dit_ff"],
                        ) + hidden_states
                    )
                    self_idx += 1
                else:
                    hidden_states = (
                        mha_cross_kv_cached(
                            h,
                            b["kv_cache_k_cross"][cross_idx],
                            b["kv_cache_v_cross"][cross_idx],
                            w["dit_cross_q_w"][cross_idx], w["dit_cross_q_b"][cross_idx],
                            w["dit_attn_out_w"][i], w["dit_attn_out_b"][i],
                            c["dit_nh"], c["dit_hd"],
                        ) + hidden_states
                    )
                    h = _layer_norm_fast(hidden_states, c["dit_dim"], norm3_w, norm3_b)
                    hidden_states = (
                        ff_gelu(
                            h, w["dit_ff_up_w_T"][i], w["dit_ff_up_b"][i],
                            w["dit_ff_down_w"][i], w["dit_ff_down_b"][i],
                            c["dit_dim"], c["dit_ff"],
                        ) + hidden_states
                    )
                    cross_idx += 1

            norm_out_w = w["norm_out_w"] if c["norm_out_has_affine"] else None
            norm_out_b = w["norm_out_b"] if c["norm_out_has_affine"] else None
            action_features_out = _layer_norm_fast(
                hidden_states, c["dit_dim"], norm_out_w, norm_out_b,
            )
            pred = F.linear(F.relu(F.linear(action_features_out, w["ad_W1_w"], w["ad_W1_b"])), w["ad_W2_w"], w["ad_W2_b"])
            pred_velocity = pred[:, -c["action_horizon"]:]
            actions = actions + dt * pred_velocity

        b["actions"].copy_(actions)

    def _build_graph(self):
        """Warmup + capture the denoising loop into a CUDA Graph."""
        self._precompute_step_constants()
        for _ in range(3):
            self._record_run()
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            self.graph.capture_begin()
            self._record_run()
            self.graph.capture_end()


    def _compute_state_features(self, state: torch.Tensor) -> torch.Tensor:
        """Compute state features outside the graph (state varies per call)."""
        w = self.weights
        expected_dim = w["se_W1_w"].shape[1]
        if state.shape[-1] < expected_dim:
            state = F.pad(state, (0, expected_dim - state.shape[-1]))
        return F.linear(F.relu(F.linear(state, w["se_W1_w"], w["se_W1_b"])), w["se_W2_w"], w["se_W2_b"])

    @torch.no_grad()
    def predict_action(
        self, vl_embs_list: List[torch.Tensor], state: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        c = self.cfg
        has_state = state is not None and c["max_state_dim"] and "se_W1_w" in self.weights

        kv_cache_k, kv_cache_v = self._compute_kv_cache(vl_embs_list)

        if self.graph is None:
            sf = self._compute_state_features(state) if has_state else None
            self._init_buffers(kv_cache_k, kv_cache_v, sf)
            self._build_graph()

        if kv_cache_k is not None:
            self.buffers["kv_cache_k_cross"].copy_(kv_cache_k)
            self.buffers["kv_cache_v_cross"].copy_(kv_cache_v)

        if has_state:
            self.buffers["state_features"].copy_(self._compute_state_features(state))

        self.buffers["actions"].normal_()

        self.graph.replay()
        return self.buffers["actions"].clone()
