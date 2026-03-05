import torch

from PIL import Image
from sglang import Engine
from sglang.srt.parser.conversation import chat_templates

class MLLMInContextSglMixin:
    def encode_condition_action_sgl(
        self, input_ids, mllm_output, **kwargs
    ):
        # prompt_embeds = mllm_output.hidden_states[-1]
        device = input_ids.device
        
        # prompt_embeds = mllm_output['meta_info']['hidden_states']
        for i in range(len(mllm_output["meta_info"]["hidden_states"])):
            mllm_output["meta_info"]["hidden_states"][i] = torch.tensor(
                mllm_output["meta_info"]["hidden_states"][i], dtype=torch.bfloat16
            )
        prompt_embeds = torch.cat(
            [
                i.unsqueeze(0) if len(i.shape) == 1 else i
                for i in mllm_output["meta_info"]["hidden_states"]
            ]
        )
        prompt_embeds = prompt_embeds.to(device)
        # print('device :', device)
        # print(prompt_embeds)
        # print(prompt_embeds.shape)
        
        # 2. 计算图片膨胀带来的偏移量 (Offset)
        # 假设 input_ids 长度为 380，embeds 长度为 507，说明图片多占了 127 个位置
        batch_size, input_seq_len = input_ids.shape
        embed_seq_len = prompt_embeds.shape[0]
        
        # 如果是 Batch Size > 1，这里需要更复杂的逻辑处理（假设这里 BS=1）
        # 偏移量 = 实际Embedding长度 - 输入Token长度
        offset = embed_seq_len - input_seq_len
        
        boa_pos = torch.where(input_ids == self.boa_token_id)[1]
        eoa_pos = torch.where(input_ids == self.eoa_token_id)[1]
        
        # 关键修正：加上偏移量
        boa_pos = boa_pos + offset
        eoa_pos = eoa_pos + offset

        # batch_size, seq_len = input_ids.shape
        # indices = torch.arange(seq_len, device=device)[None, :].expand(
        #     batch_size, -1
        # )
        
        # 4. 生成 Mask (基于 Embedding 的真实长度)
        # indices 范围应该是 [0, 507)，而不是 [0, 380)
        indices = torch.arange(embed_seq_len, device=device)[None, :].expand(
            batch_size, -1
        )
        mask = (indices > boa_pos[:, None]) & (indices < eoa_pos[:, None])
        mask = mask.to(device)

        # 5. 提取 Embedding
        # 此时 mask 的形状是 [1, 507]，prompt_embeds 是 [507, 2048]，可以匹配
        # 注意：这里假设 batch_size = 1，如果 > 1，prompt_embeds 需要先 reshape 成 [B, L, D]
        if batch_size == 1:
            prompt_embeds = prompt_embeds.unsqueeze(0) # [1, 507, 2048]
            
        prompt_embeds = prompt_embeds[mask].view(
            batch_size, -1, prompt_embeds.size(-1)
        )

        return prompt_embeds

class MantisEngineSglMixin:
    def _preprocess_sgl(self, inputs: dict):
        image_main = inputs['image_main']   # numpy array
        image_wrist = inputs['image_wrist'] # numpy array
        instruction = inputs.get('instruction', "")

        # 1. 转为 PIL Image
        pil_main = Image.fromarray(image_main)
        pil_wrist = Image.fromarray(image_wrist)

        # 2. (可选) 如果你必须强制 Resize 到 512/256，在这里做
        # 注意：Qwen2-VL 擅长处理动态分辨率，强行 Resize 可能会降低性能
        # 如果必须保留原本逻辑：
        pil_main = pil_main.resize((512, 512))
        pil_wrist = pil_wrist.resize((256, 256))

        return {
            # 直接返回 PIL 对象列表
            "image_list": [pil_main, pil_wrist], 
            "instruction": instruction
        }
    
    def _sample_action_sgl(self, model_instance, processed_input):
        with torch.autocast(device_type=self.device, dtype=torch.bfloat16):
            return model_instance.sample_actions_sgl(
                caption=processed_input['instruction'],
                input_images=processed_input['image_list'],
                num_images_per_prompt=1,
                gap=25, # 源码默认值
                eval_mode=None # 默认为 None
            )


class MantisSglMixin:
    def init_sgl(self):
        model_path = "/inspire/hdd/global_user/yangyi-253108120173/inspire_shared/mount/advanced-machine-learning-and-deep-learning-applications/cyy/ckpts/mantis/mllm_backbone"
        self.chat_template = "qwen2-vl"
        self.mllm_engine = Engine(model_path=model_path, chat_template=self.chat_template, log_level="warning", enable_return_hidden_states=True)
    
    def sample_actions_sgl(
        self,
        caption="",
        input_images=None,
        num_images_per_prompt: int = 1,
        cfg_scale: float = 0,
        use_ddim: bool = True,
        num_ddim_steps: int = 10,
        **kwargs,
    ):
        gaps = kwargs.get("gap")
        eval_mode = kwargs.get("eval_mode")
        device = next(self.parameters()).device
        # print("next(self.parameters()).device:",device)
    
        if not isinstance(caption, list):
            caption = [caption]
        if not isinstance(gaps, list):
            gaps = [gaps]

        # if input_images is not None:
        #     if isinstance(input_images, list) and not isinstance(input_images[0], list):
        #         input_images = [[img] for img in input_images]
        #     elif isinstance(input_images, PIL.Image.Image):
        #         input_images = [[input_images]]
        #     assert isinstance(input_images, list) and all(
        #         isinstance(sublist, list) for sublist in input_images
        #     ), "input_images needs to be a nested list"

        bsz = len(caption)

        tokenize_func = self.get_tokenize_fn()
        tokenizer = self.get_tokenizer()

        # input_ids, attention_mask, pixel_values, image_sizes, _ = tokenize_func(
        #     tokenizer, caption, gaps, input_images, training_mode="action"
        # )
        processor_output = tokenize_func(
            tokenizer, caption, gaps, input_images, training_mode="action"
        )

        # Repeat pixel_values and conditions for each image per prompt
        processor_output = tokenize_func(
            tokenizer, caption, gaps, input_images, training_mode="action"
        )

        # 2. 提取并清理视觉特征
        pixel_values = processor_output['pixel_values']
        image_grid_thw = processor_output['image_grid_thw']

        # 【关键步骤 1】降维：3D [1, N, D] -> 2D [N, D]
        if pixel_values.dim() == 3:
            pixel_values = pixel_values.flatten(0, 1)

        # 【关键步骤 2】构造纯净字典
        # 绝对不要把 input_ids 或 attention_mask 放进去！
        visual_feature_dict = {
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
            "format": "processor_output",  # 显式声明格式
        }

        # 3. 准备 input_ids
        input_ids = processor_output['input_ids']
        if torch.is_tensor(input_ids):
             input_ids_list = input_ids.cpu().tolist()
        else:
             input_ids_list = input_ids

        # 4. 构造 image_data 嵌套结构
        # Batch Size = 1，所以外层是一个列表
        # 内层列表：因为我们将多张图的特征融合进了一个 dict，所以内层只放这一个 dict
        sgl_image_data = [[visual_feature_dict]]

        # print(f"[Debug] Visual Dict Keys: {visual_feature_dict.keys()}")
        # print(f"[Debug] Pixel Values Shape: {pixel_values.shape}")
        # attention_mask = attention_mask.to(device=device).repeat_interleave(
        #     num_images_per_prompt, dim=0
        # )
        # pixel_values = (
        #     pixel_values.to(device=device)
        #     .reshape(bsz, -1, *pixel_values.shape[1:])
        #     .repeat_interleave(num_images_per_prompt, dim=0)
        #     .flatten(0, 1)
        #     if pixel_values is not None
        #     else None
        # )
        # print("pixel_values: ", pixel_values)
        # print("pixel_values shape: ", pixel_values.shape)
        # image_sizes = (
        #     image_sizes.to(device=device).repeat_interleave(
        #         num_images_per_prompt, dim=0
        #     )
        #     if image_sizes is not None
        #     else None
        # )
        flat_input_images = []
        if input_images:
            for item in input_images:
                if isinstance(item, list):
                    flat_input_images.extend(item)
                else:
                    flat_input_images.append(item)
                    
        conv = chat_templates[self.chat_template].copy()
        conv.append_message(conv.roles[0], f"{caption}: {conv.image_token * len(flat_input_images)}")
        conv.append_message(conv.roles[1], "")
        conv.image_data = flat_input_images
        # print(conv.get_prompt())
        # print("input_images", flat_input_images)
        # for i in flat_input_images:
        #     print(i)
        #     print(type(i))

        # mllm_output = self.mllm_engine.generate(
        #     prompt=conv.get_prompt(),
        #     image_data = flat_input_images,
        #     return_hidden_states=True,
        # )
        
        mllm_output = self.mllm_engine.generate(
            input_ids=input_ids_list,
            image_data = sgl_image_data,
            return_hidden_states=True,
        )
        # print("MLLM output:")
        mllm_output = mllm_output[0]
        # print(mllm_output.keys())
        # print(mllm_output['meta_info'].keys())

        action_prompt_embeds = self.model.encode_condition_action_sgl(
            input_ids=input_ids,
            mllm_output=mllm_output, 
        )
        action_prompt_embeds = action_prompt_embeds.to(device)
        # cognition_features = action_prompt_embeds[:, -1, :]
        cognition_features = action_prompt_embeds
        
        # print("action_prompt_embeds shape: ", action_prompt_embeds.shape)
        # print("action_prompt_embeds device: ", action_prompt_embeds.device)
        # print("cognition_features device: ", cognition_features.device)
        
        using_cfg = cfg_scale > 1.0

        model_dtype = next(self.model.policy_head.net.parameters()).dtype
        B = cognition_features.shape[0]
        # cognition_features = cognition_features.unsqueeze(1).to(model_dtype)  # [B, 1, D]
        cognition_features = cognition_features.to(model_dtype)

        # Sample random noise
        noise = torch.randn(B, self.model.policy_head.future_action_window_size, self.model.policy_head.in_channels, device=cognition_features.device).to(model_dtype)  #[B, T, D]
    
        # Setup classifier-free guidance:
        if using_cfg:
            noise = torch.cat([noise, noise], 0)
            uncondition = self.model.policy_head.net.z_embedder.uncondition
            uncondition = uncondition.unsqueeze(0)  #[1, D]
            uncondition = uncondition.expand(B, 1, -1) #[B, 1, D]
            z = torch.cat([cognition_features, uncondition], 0)
            cfg_scale = cfg_scale
            model_kwargs = dict(z=z, cfg_scale=cfg_scale)
            sample_fn = self.model.policy_head.net.forward_with_cfg
        else:
            model_kwargs = dict(z=cognition_features)
            sample_fn = self.model.policy_head.net.forward

        if use_ddim and num_ddim_steps is not None:
            # DDIM Sampling
            if self.model.policy_head.ddim_diffusion is None:
                self.model.policy_head.create_ddim(ddim_step=num_ddim_steps)
            samples = self.model.policy_head.ddim_diffusion.ddim_sample_loop(
                sample_fn, 
                noise.shape, 
                noise, 
                clip_denoised=False,
                model_kwargs=model_kwargs,
                progress=False,
                device=cognition_features.device,
                eta=0.0
            )
        else:
            # DDPM Sampling
            samples = self.model.policy_head.diffusion.p_sample_loop(
                sample_fn, 
                noise.shape, 
                noise, 
                clip_denoised=False,
                model_kwargs=model_kwargs,
                progress=False,
                device=cognition_features.device
            )
        if using_cfg:
            samples, _ = samples.chunk(2, dim=0)
        actions = samples[0].cpu().numpy()

        ###### Attention Score ######
        relation, num_patches = None, None
        if eval_mode in ["adaptive_temporal_ensemble"]:
            outputs_attentions = mllm_output.attentions
            attn_tensor = torch.stack([attn.to(torch.float32) for attn in outputs_attentions], dim=0)
            attn_map = attn_tensor.mean(dim=(0, 2))
            attn_map = attn_map.squeeze(0)
            tokenizer = getattr(self.model.tokenizer, "tokenizer", self.model.tokenizer)

            v_token_start = (input_ids == self.model.vision_start_token_id).nonzero(as_tuple=True)[1][0].item()
            v_token_end   = (input_ids == self.model.vision_end_token_id).nonzero(as_tuple=True)[1][0].item()
            t_token_start = (input_ids == self.model.vision_end_token_id).nonzero(as_tuple=True)[1][1].item()
            t_token_end = (input_ids == self.model.im_end_token_id).nonzero(as_tuple=True)[1][1].item()

            relation = attn_map[t_token_start + 1 : t_token_end, v_token_start + 1 : v_token_end]
            relation = relation.mean(dim=0).cpu()
            num_patches = v_token_end - v_token_start - 1
        ###### Attention Score ######
    
        return actions, relation, num_patches