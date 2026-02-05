import torch
import logging
import numpy as np
import json
import os
import time
# from PIL import Image
from typing import Optional, Dict, Any
from torchvision.transforms import v2
from torchvision.transforms.functional import to_tensor
from torchvision.transforms import functional

from .mantis_flow_models.mantis import Mantis
from .engine_base import EngineBase

logger = logging.getLogger(__name__)


def resize_with_pad(img, size):
    h, w = functional.get_image_size(img)[::-1]
    s = size / max(h, w)
    nh, nw = int(h * s), int(w * s)

    img = v2.Resize((nh, nw))(img)
    return functional.pad(
        img,
        [(size - nw) // 2, (size - nh) // 2,
         (size - nw + 1) // 2, (size - nh + 1) // 2],
        fill=0
    )


def _make_transform(size):
    return v2.Compose([lambda img: resize_with_pad(img, size)])


class MantisFlowEngine(EngineBase):
    def __init__(
        self, 
        model_path: str, 
        norm_file_path: str,
        checkpoint_sub_path: str = "model.pt", # 源码中是直接加载 model.pt
        device: str = "cuda",
        target_image_size: int = 512,
        vae_downsample_f: int = 32
    ):
        super().__init__(model_path, device)
        self.norm_file_path = norm_file_path
        self.checkpoint_sub_path = checkpoint_sub_path
        self.target_image_size = target_image_size
        self.vae_downsample_f = vae_downsample_f
        
        self.norm_stats = None
        self.unnorm_key = None

    def load_model(self):
        logger.info(f"Loading MantisFlow base model from: {self.model_path}")
        
        input_size = self.target_image_size // self.vae_downsample_f
        self.model = Mantis.from_pretrained(
            self.model_path,
            input_size=input_size,
            ignore_mismatched_sizes=True,
        )

        full_ckpt_path = os.path.join(self.model_path, self.checkpoint_sub_path)
        if os.path.exists(full_ckpt_path):
            logger.info(f"Loading fine-tuned weights from: {full_ckpt_path}")
            state_dict = torch.load(full_ckpt_path, map_location='cpu')
            self.model.load_state_dict(state_dict)
        else:
            logger.warning(f"Checkpoint not found at {full_ckpt_path}, using base weights.")

        if hasattr(self.model.model, 'transformer'):
            del self.model.model.transformer
        if hasattr(self.model.model, 'connector'):
            del self.model.model.connector
        if hasattr(self.model.model, 'vae'):
            del self.model.model.vae

        self.model.to(self.device)
        self.model.eval()

        logger.info(f"Loading norm stats from: {self.norm_file_path}")
        with open(self.norm_file_path, "r") as f:
            self.norm_stats = json.load(f)

        self.unnorm_key = "unscrew_the_bottle_cap"

        
    def _preprocess(self, inputs: dict):
        image_main = inputs['image_main']
        image_wrist = inputs['image_wrist']
        instruction = inputs.get('instruction', "")
        states = inputs.get('state', "")
        
        print(111111111111111)
        print(states)
        
        state_norm_stats = self.norm_stats[self.unnorm_key]["observation.state"]
        state_high, state_low = np.array(state_norm_stats["max"]), np.array(state_norm_stats["min"])
        
        states = 2 * (states - state_low) / (state_high - state_low) - 1
        states = torch.from_numpy(states).float().unsqueeze(0)
        
        states=states.to(next(self.model.parameters()).device)
    
        image_main_tensor = to_tensor(image_main)
        image_wrist_tensor = to_tensor(image_wrist)

        primary_image_transform = _make_transform(512)
        wrist_image_transform = _make_transform(256)

        image_main_tensor = primary_image_transform(image_main_tensor)
        image_wrist_tensor = wrist_image_transform(image_wrist_tensor)

        return {
            "image_tensor_list": [[image_main_tensor, image_wrist_tensor]],
            "instruction": instruction,
            "states": states
        }
        
    def _postprocess(self, output_action):

        stats = self.norm_stats[self.unnorm_key]["action"]
        action_high = np.array(stats["max"])
        action_low = np.array(stats["min"])

        unnorm_actions = (
            0.5 * (output_action + 1) * (action_high - action_low)
            + action_low
        )

        logger.info(f'unnorm actions: {unnorm_actions}')
        return unnorm_actions

    @torch.no_grad()
    def predict(self, input_data: dict) -> dict:
        processed_input = self._preprocess(input_data)
        model_instance = self.model.module if hasattr(self.model, "module") else self.model
        
        with torch.autocast(device_type=self.device, dtype=torch.bfloat16):
            print(111111111111)
            print(processed_input['states'])
            output_action = model_instance.sample_actions(
                caption=processed_input['instruction'],
                input_images=processed_input['image_tensor_list'],
                num_images_per_prompt=1,
                states=processed_input['states'],
            )
        final_action = self._postprocess(output_action)
        return {
            "action": final_action, # numpy array
            "status": "ok"
        }

    def _get_dummy_input(self):
        """Warmup 用的假数据"""
        return {
            "image_main": np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8),
            "image_wrist": np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8),
            "instruction": "warm up"
        }


if __name__ == "__main__":
    engine = MantisFlowEngine(
        model_path="/data1/cyy/models/Yysrc/LIBERO-Spatial",  # 替换为实际路径
        norm_file_path="/data1/cyy/piper-vla/inference/mantis_models/norm_stats.json"  # 替换为实际路径
    )
    engine.load_model()
    engine.warmup()

    # 构造假输入
    test_input = {
        "image_main": np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8),
        "image_wrist": np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8),
        "instruction": "Pick up the red cup"
    }

    output = engine.predict(test_input)
    logger.info("Predicted action:", output["action"])