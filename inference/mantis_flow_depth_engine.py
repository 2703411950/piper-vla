import os
import sys
import json
import time
import torch
import numpy as np
import logging
from torchvision.transforms.functional import to_tensor

from .engine_base import EngineBase
from .mantis_flow_depth_models.mantis import Mantis
from .utils.transforms import _make_transform, normalize_and_pad, unnormalize_and_unpad

logger = logging.getLogger(__name__)

class MantisFlowDepthEngine(EngineBase):
    def __init__(self, 
                 model_path: str, 
                 norm_file_path: str, 
                 norm_key: str, 
                 device: str = "cuda", 
                 checkpoints_dir: str = None, 
                 max_state_dim: int = 14, 
                 max_action_dim: int = 14,
                 primary_image_size: int = 256, 
                 auxiliary_image_size: int = 256,
                 target_image_size: int = 512, 
                 vae_downsample_f: int = 32):
        """
        Mantis 推理引擎
        :param model_path: HuggingFace 模型路径或 ID
        :param norm_file_path: 归一化统计文件路径 (如 configs/norm_stats.json)
        :param norm_key: 归一化统计文件中的对应任务 key
        :param device: 推理设备 (默认 cuda)
        :param checkpoints_dir: 额外的模型权重路径 (如果有的话)
        """
        super().__init__(model_path, device)
        self.norm_file_path = norm_file_path
        self.norm_key = norm_key
        self.checkpoints_dir = checkpoints_dir
        self.max_state_dim = max_state_dim
        self.max_action_dim = max_action_dim
        self.primary_image_size = primary_image_size
        self.auxiliary_image_size = auxiliary_image_size
        self.target_image_size = target_image_size
        self.vae_downsample_f = vae_downsample_f
        
        # 加载数据归一化状态
        with open(self.norm_file_path, 'r') as f:
            norm_stats = json.load(f)
        self.norm_stats = norm_stats[self.norm_key]
        
        # 生成图像变换函数
        self.primary_transform = _make_transform(self.primary_image_size)
        self.auxiliary_transform = _make_transform(self.auxiliary_image_size)
        
    def load_model(self):
        logger.info(f"Loading Mantis model from: {self.model_path}")
        input_size = self.target_image_size // self.vae_downsample_f
        
        self.model = Mantis.from_pretrained(
            self.model_path,
            input_size=input_size,
            ignore_mismatched_sizes=True,
        )
        
        if self.checkpoints_dir:
            logger.info(f"Loading additional checkpoints from: {self.checkpoints_dir}")
            state_dict = torch.load(
                f"{self.checkpoints_dir}/model.pt",
                map_location='cpu'
            )
            self.model.load_state_dict(state_dict)
            
        # 移除训练才需要的模块（参考 mantis_vla_utils.py 节省内存）
        if hasattr(self.model.model, 'transformer'):
            del self.model.model.transformer
        if hasattr(self.model.model, 'connector'):
            del self.model.model.connector
        if hasattr(self.model.model, 'vae'):
            del self.model.model.vae
            
        self.model = self.model.to(dtype=torch.bfloat16, device=self.device)
        self.model.eval()
        logger.info("Mantis model loaded successfully.")

    def _get_dummy_input(self):
        """返回假数据用于 warmup"""
        # 构建 4 个相机的假图像 (按照 deploy_policy.py 里的输入格式要求)
        dummy_img = np.zeros((self.primary_image_size, self.primary_image_size, 3), dtype=np.uint8)
        dummy_state = np.zeros((self.max_state_dim,), dtype=np.float32)
        
        return {
            "instruction": "Dummy instruction for warmup.",
            "head_camera": dummy_img,
            "left_camera": dummy_img,
            "right_camera": dummy_img,
            "history_head_camera": dummy_img,
            "state": dummy_state
        }

    @torch.inference_mode()
    def predict(self, input_data: dict) -> dict:
        """
        同步推理接口。
        :param input_data: 包含以下 key 的字典：
            - instruction: str, 文本指令
            - head_camera: np.array (H, W, 3), RGB 主相机当前帧
            - left_camera: np.array (H, W, 3), RGB 左侧相机
            - right_camera: np.array (H, W, 3), RGB 右侧相机
            - history_head_camera: np.array (H, W, 3), RGB 历史主相机帧
            - state: np.array (D,), 机器人本体关节/动作状态数组
        :return: {'action': np.array, ...}
        """
        # (可选) 当未调用 warmup 时可先检查
        # if not self.is_ready:
        #     self.warmup()
            
        instruction = input_data["instruction"]
        
        # 1. 准备图像输入 (编码视觉观测) 
        head_camera_tensor = to_tensor(input_data["head_camera"])
        left_camera_tensor = to_tensor(input_data["left_camera"])
        right_camera_tensor = to_tensor(input_data["right_camera"])
        history_head_camera_tensor = to_tensor(input_data["history_head_camera"])
        
        input_images = [[
            self.auxiliary_transform(history_head_camera_tensor),
            self.primary_transform(head_camera_tensor),
            self.auxiliary_transform(left_camera_tensor),
            self.auxiliary_transform(right_camera_tensor),
        ]]
        
        # 2. 准备状态输入 (归一化 state)
        state_np = input_data["state"]
        state_tensor = torch.tensor(state_np, dtype=torch.float32)
        state_tensor = normalize_and_pad(state_tensor, self.norm_stats['action'], self.max_state_dim).unsqueeze(0)
        
        model_dtype = next(self.model.model.policy_head.parameters()).dtype
        state_tensor = state_tensor.to(dtype=model_dtype, device=self.device)
        
        # 3. 模型推理
        with torch.autocast(device_type=self.device if "cuda" in self.device else "cpu", dtype=torch.bfloat16):
            actions = self.model.sample_actions(
                caption=instruction,
                input_images=input_images,
                num_images_per_prompt=1,
                states=state_tensor,
            )
            
        # 4. 后处理 action (反归一化)
        actions_tensor = torch.tensor(actions)
        actions_unnorm = unnormalize_and_unpad(actions_tensor, self.norm_stats['action'], self.max_action_dim)
        
        return {
            "action": actions_unnorm.numpy(),
        }

if __name__ == "__main__":
    import argparse
    import time
    
    # 将父级目录加入到 path 中，解决直接运行时的 ImportError relative import 报错
    import sys
    import os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    
    # 测试 MantisFlowDepthEngine 真实加载模型推理
    logging.basicConfig(level=logging.INFO)
    print("Testing MantisFlowDepthEngine initialization with real model...")
    
    # 用户指定的真实模型路径
    model_path = "/inspire/hdd/project/qproject-fundationmodel/yangyi-253108120173/yangyi/RoboTwin/policy/Mantis_flow_depth/output_robotwin_all/mantis_robotwin_all/checkpoint-36000"
    
    # 需要提供真实的 norm_file_path 和 norm_key
    # 假设归一化文件在模型路径或项目某处，或者这里填写一个已知可用的文件路径
    # 如果运行报错找不到此文件，请替换为正确的 norm_stats.json 路径
    norm_file_path = os.path.join(model_path, "norm_stats.json")
    if not os.path.exists(norm_file_path):
        # 尝试使用 inference/mantis_models 下的 norm 文件
        norm_file_path = "/inspire/hdd/global_user/yangyi-253108120173/inspire_shared/mount/advanced-machine-learning-and-deep-learning-applications/cyy/piper-vla/inference/mantis_models/norm_stats.json"
        
    norm_key = "test" # 请根据实际的 task_name 修改
    
    try:
        engine = MantisFlowDepthEngine(
            model_path=model_path,
            norm_file_path=norm_file_path, 
            norm_key=norm_key,
            device="cuda" if torch.cuda.is_available() else "cpu"
        )
        
        # 加载真实模型权重
        engine.load_model()
        
        print(f"Testing predict pipeline on device: {engine.device}")
        dummy_input = engine._get_dummy_input()
        
        # warmup 
        print("Warming up...")
        for _ in range(2):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            engine.predict(dummy_input)
            
        print("Warmup finished.")
        
        num_test = 20
        print(f"\n🚀 Running {num_test} inference tests...")
        total_time = 0.0
        total_actions = 0
        
        for i in range(num_test):
            test_input = engine._get_dummy_input()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_start = time.time()
            output = engine.predict(test_input)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_end = time.time()
            
            run_time = t_end - t_start
            total_time += run_time
            chunk_size = output["action"].shape[0] if isinstance(output["action"], np.ndarray) else 1
            total_actions += chunk_size
            
            print(f"  - Step {i+1}: Cost {run_time*1000:.2f} ms")
            if i == 0:
                print(f"    Action output shape: {output['action'].shape}")
                print(f"    First 5 action elements: {output['action'][0][:5] if output['action'].ndim > 1 else output['action'][:5]}")

        avg_time = total_time / num_test
        inference_fps = num_test / total_time
        action_fps = total_actions / total_time
        print("\n" + "=" * 45)
        print("📊 Action Output Frequency Test Report")
        print("=" * 45)
        print(f"Average time per inference: {avg_time*1000:.2f} ms")
        print(f"Average Inference (FPS): {inference_fps:.2f} Hz")
        print(f"Average Action Output FPS: {action_fps:.2f} Hz")
        print("=" * 45)
        print("MantisFlowDepthEngine test passed!")
        
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()

