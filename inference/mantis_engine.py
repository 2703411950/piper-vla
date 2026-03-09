import torch
import torch.profiler
import logging
import numpy as np
import json
import os
import time
from PIL import Image
from typing import Optional, Dict, Any
from torchvision.transforms import v2
from torchvision.transforms.functional import to_tensor
from torchvision.transforms import functional

# 导入你提供的源码类
# 假设你的源码在 models.mantis_src 包下
from .mantis_models.mantis import Mantis
from .engine_base import EngineBase
from .sgl_mixin import MantisEngineSglMixin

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


class MantisEngine(EngineBase, MantisEngineSglMixin):
    def __init__(
        self, 
        model_path: str, 
        norm_file_path: str,
        checkpoint_sub_path: str = "model.pt", # 源码中是直接加载 model.pt
        device: str = "cuda",
        target_image_size: int = 512,
        vae_downsample_f: int = 32,
        use_sgl: bool = True
    ):
        """
        :param model_path: HuggingFace 模型路径 (Mantis.from_pretrained 用)
        :param norm_file_path: 数据集统计信息 json 文件路径 (用于反归一化)
        :param checkpoint_sub_path: 具体的权重文件名 (源码逻辑加载的是 .pt)
        """
        super().__init__(model_path, device)
        self.norm_file_path = norm_file_path
        self.checkpoint_sub_path = checkpoint_sub_path
        self.target_image_size = target_image_size
        self.vae_downsample_f = vae_downsample_f
        self.use_sgl = use_sgl
        
        self.norm_stats = None
        self.unnorm_key = None # 用于缓存当前使用的数据集 key

    def load_model(self):
        logger.info(f"Loading Mantis base model from: {self.model_path}")
        
        input_size = self.target_image_size // self.vae_downsample_f

        # 1. 加载基础模型结构
        # 对应源码: self.model = Mantis.from_pretrained(...)
        self.model = Mantis.from_pretrained(
            self.model_path,
            input_size=input_size,
            ignore_mismatched_sizes=True,
        )
        # self.model.save_split_weights("/inspire/hdd/global_user/yangyi-253108120173/inspire_shared/mount/advanced-machine-learning-and-deep-learning-applications/cyy/ckpts/mantis")

        # 2. 加载特定 Checkpoint 权重
        # 对应源码: state_dict = torch.load(...)
        full_ckpt_path = os.path.join(self.model_path, self.checkpoint_sub_path)
        if os.path.exists(full_ckpt_path):
            logger.info(f"Loading fine-tuned weights from: {full_ckpt_path}")
            state_dict = torch.load(full_ckpt_path, map_location='cpu')
            self.model.load_state_dict(state_dict)
        else:
            logger.warning(f"Checkpoint not found at {full_ckpt_path}, using base weights.")

        # 3. 内存优化 (删除推理不需要的模块)
        # 对应源码: del self.model.model.transformer ...
        if hasattr(self.model.model, 'transformer'):
            del self.model.model.transformer
        if hasattr(self.model.model, 'connector'):
            del self.model.model.connector
        if hasattr(self.model.model, 'vae'):
            del self.model.model.vae
        
        # 4. 移动到设备并设置 eval 模式
        self.model.to(self.device)
        self.model.eval()

        # 4.5. 初始化 SGLang (如果启用)
        if self.use_sgl:
            logger.info("Initializing SGLang engine...")
            self.model.init_sgl()

        # 5. 加载归一化统计数据
        # 对应源码: with open(norm_file_path, "r") as f ...
        logger.info(f"Loading norm stats from: {self.norm_file_path}")
        with open(self.norm_file_path, "r") as f:
            self.norm_stats = json.load(f)
            
        # 自动确定 unnorm_key (对应源码 _check_unnorm_key)
        # if len(self.norm_stats) == 1:
        #     self.unnorm_key = next(iter(self.norm_stats.keys()))
        #     logger.info(f"unnorm_key: {self.unnorm_key}")
        # else:
        #     # 简单起见，默认取第一个，实际生产可能需要配置指定
        #     self.unnorm_key = list(self.norm_stats.keys())[0]
        #     logger.info(f"unnorm_key: {self.unnorm_key}")
        self.unnorm_key = "unscrew_the_bottle_cap"
        # self.unnorm_key = "unscrew_the_bottle_cap_agibot"
            
        # logger.warning(f"Multiple datasets found, default using: {self.unnorm_key}")
        
    def _preprocess(self, inputs: dict):
        """
        支持 image_main 和 image_wrist 两个视角
        Inputs: {'image_main': np.ndarray, 'image_wrist': np.ndarray, 'instruction': str}
        Returns: {'image_tensor_list': [Tensor, Tensor], 'instruction': str}
        """
        image_main = inputs['image_main']  # (H, W, 3) uint8
        image_wrist = inputs['image_wrist']  # (H, W, 3) uint8
        instruction = inputs.get('instruction', "")

        # # ------------------- 新增日志与保存逻辑 Start -------------------
        # try:
        #     # 1. 准备保存目录
        #     log_dir = "log"
        #     if not os.path.exists(log_dir):
        #         os.makedirs(log_dir)

        #     # 生成时间戳 ID，避免文件名冲突
        #     timestamp = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"

        #     # 2. 写入日志
        #     logger.info(f"[{timestamp}] Processing Instruction: {instruction}")
            
        #     # 记录 Main 图像信息
        #     logger.info(f"[{timestamp}] Image Main Shape: {image_main.shape}, Dtype: {image_main.dtype}")
        #     logger.info(f"[{timestamp}] Image Main Stats - Min: {image_main.min()}, Max: {image_main.max()}, Mean: {image_main.mean():.2f}")
        #     # 注意：直接打印完整数组非常大，这里打印 Numpy 的默认摘要视图
        #     logger.info(f"[{timestamp}] Image Main Array Content:\n{image_main}")

        #     # 记录 Wrist 图像信息
        #     logger.info(f"[{timestamp}] Image Wrist Shape: {image_wrist.shape}, Dtype: {image_wrist.dtype}")
        #     logger.info(f"[{timestamp}] Image Wrist Stats - Min: {image_wrist.min()}, Max: {image_wrist.max()}, Mean: {image_wrist.mean():.2f}")
        #     logger.info(f"[{timestamp}] Image Wrist Array Content:\n{image_wrist}")

        #     # 3. 保存图像到 log 目录
        #     save_path_main = os.path.join(log_dir, f"img_main_{timestamp}.jpg")
        #     save_path_wrist = os.path.join(log_dir, f"img_wrist_{timestamp}.jpg")

        #     # 将 numpy 数组转换为 PIL 图片并保存
        #     Image.fromarray(image_main).save(save_path_main)
        #     Image.fromarray(image_wrist).save(save_path_wrist)
            
        #     logger.info(f"[{timestamp}] Saved debug images to: {save_path_main}, {save_path_wrist}")

        # except Exception as e:
        #     logger.error(f"Error logging/saving debug info: {e}")
        # # ------------------- 新增日志与保存逻辑 End -------------------


        # 推荐的新写法，替换 ToTensor
        image_main_tensor = to_tensor(image_main)
        image_wrist_tensor = to_tensor(image_wrist)

        # resize和center crop
        primary_image_transform = _make_transform(512)
        wrist_image_transform = _make_transform(256)

        image_main_tensor = primary_image_transform(image_main_tensor)
        image_wrist_tensor = wrist_image_transform(image_wrist_tensor)

        return {
            "image_list": [[image_main_tensor, image_wrist_tensor]],
            "instruction": instruction
        }
        
    def _postprocess(self, output_action, relation, num_patches):
        """
        执行反归一化逻辑 (Un-normalization)
        完全复刻 MantisVLA.inference 中的数学逻辑
        """
        # 获取统计信息
        stats = self.norm_stats[self.unnorm_key]["action"]
        action_high = np.array(stats["max"])
        action_low = np.array(stats["min"])

        # 反归一化公式: 0.5 * (x + 1) * (max - min) + min
        unnorm_actions = (
            0.5 * (output_action + 1) * (action_high - action_low)
            + action_low
        )
        
        # 夹爪二值化处理
        # 源码: unnorm_actions[..., -1] = np.where(unnorm_actions[..., -1] >= 0.5, -1.0, 1.0)
        # unnorm_actions[..., -1] = np.where(unnorm_actions[..., -1] >= 0.5, 0.0, 1.0)

        # 这里我们只返回动作，忽略 attention relation，除非业务需要
        logger.info(f'unnorm actions: {unnorm_actions}')
        return unnorm_actions

    def _sample_action(self, model_instance, processed_input):
        with torch.autocast(device_type=self.device, dtype=torch.bfloat16):
            return model_instance.sample_actions(
                caption=processed_input['instruction'],
                input_images=processed_input['image_list'],
                num_images_per_prompt=1,
                gap=25, # 源码默认值
                eval_mode=None # 默认为 None
            )

    @torch.no_grad()
    def predict(self, input_data: dict) -> dict:
        """
        标准推理接口
        """
        # 1. 预处理
        if self.use_sgl:
            processed_input = self._preprocess_sgl(input_data)
        else:
            processed_input = self._preprocess(input_data)
        
        
        # 2. 模型推理 (对应源码 inference 中的 model.sample_actions)
        # 获取内部模型 (处理 DDP module 包装情况)
        model_instance = self.model.module if hasattr(self.model, "module") else self.model
        
        # with torch.autocast(device_type=self.device, dtype=torch.bfloat16):
        #     output_action, relation, num_patches = model_instance.sample_actions_sgl(
        #         caption=processed_input['instruction'],
        #         input_images=processed_input['image_list'],
        #         num_images_per_prompt=1,
        #         gap=25, # 源码默认值
        #         eval_mode=None # 默认为 None
        #     )
        
        # with torch.autocast(device_type=self.device, dtype=torch.bfloat16):
        # output_action, relation, num_patches = model_instance.sample_actions(
        #     caption=processed_input['instruction'],
        #     input_images=processed_input['image_list'],
        #     num_images_per_prompt=1,
        #     gap=25, # 源码默认值
        #     eval_mode=None # 默认为 None
        # )
        
        if self.use_sgl:
            output_action, relation, num_patches = self._sample_action_sgl(model_instance, processed_input)
        else:
            output_action, relation, num_patches = self._sample_action(model_instance, processed_input)

        # 3. 后处理 (反归一化)
        # 此时 output_action 还在 GPU 上，或者已经是 tensor，Mantis 源码里看似 output_action 出来是 Tensor
        # sample_actions 返回的是 numpy 还是 tensor? 
        # 查看源码 sample_actions 最后: samples[0].cpu().numpy() -> 返回的是 numpy
        
        final_action = self._postprocess(output_action, relation, num_patches)

        # 如果输出是时间序列 (T, D)，我们通常只需要第一帧或整个轨迹
        # 这里直接返回整个轨迹，由 Robot Client 决定执行策略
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
    # 简单测试 MantisEngine
    engine = MantisEngine(
        model_path="/inspire/hdd/global_user/yangyi-253108120173/inspire_shared/mount/advanced-machine-learning-and-deep-learning-applications/cyy/Mantis/output_unscrew_the_bottle_cap_agibot_image_action/mantis_unscrew_the_bottle_cap_image_action_agibot/checkpoint-54750",  # 替换为实际路径
        norm_file_path="inference/mantis_models/norm_stats.json",  # 替换为实际路径
        use_sgl=True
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

    # ================= PyTorch Profiler：定位性能瓶颈 =================
    num_profiler_warmup = 2
    num_profiler_active = 5
    trace_dir = "profiler_trace"
    os.makedirs(trace_dir, exist_ok=True)

    def _run_one_step(step_idx):
        test_input = engine._get_dummy_input()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        output = engine.predict(test_input)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return output

    print(f"\n🔬 PyTorch Profiler: warmup={num_profiler_warmup}, active={num_profiler_active}")
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        schedule=torch.profiler.schedule(
            wait=0,
            warmup=num_profiler_warmup,
            active=num_profiler_active,
            repeat=1,
        ),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(trace_dir),
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
        with_flops=True,
    ) as prof:
        for step in range(num_profiler_warmup + num_profiler_active):
            _run_one_step(step)
            prof.step()

    # 打印按 CPU 时间排序的 Top 算子
    print("\n" + "=" * 60)
    print("📊 PyTorch Profiler 报告 (按 CPU 时间排序 Top 20)")
    print("=" * 60)
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=20))

    # 打印按 CUDA 时间排序的 Top 算子（若有 GPU）
    if torch.cuda.is_available():
        print("\n" + "=" * 60)
        print("📊 PyTorch Profiler 报告 (按 CUDA 时间排序 Top 20)")
        print("=" * 60)
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))

    # 导出 Chrome Trace，可用 Chrome 打开 chrome://tracing 加载
    trace_path = os.path.join(trace_dir, "mantis_engine_trace.json")
    prof.export_chrome_trace(trace_path)
    print(f"\n📁 Chrome Trace 已保存: {trace_path}")
    print("   在 Chrome 地址栏打开 chrome://tracing ，Load 该文件可查看时间线。")

    # ================= 频率测试逻辑（可选，不包在 profiler 里） =================
    num_test = 20
    print(f"\n🚀 进行 {num_test} 次动作输出频率测试...")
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
        chunk_size = output["action"].shape[0]
        total_actions += chunk_size
        print(f"  - 第 {i+1} 次: 耗时 {run_time*1000:.2f} ms, 生成动作数 {chunk_size}")

    avg_time = total_time / num_test
    inference_fps = num_test / total_time
    action_fps = total_actions / total_time
    print("\n" + "=" * 45)
    print("📊 动作输出频率测试报告")
    print("=" * 45)
    print(f"平均单次推理耗时 : {avg_time*1000:.2f} ms")
    print(f"平均推理频率 (FPS) : {inference_fps:.2f} Hz")
    print(f"平均动作输出频率   : {action_fps:.2f} Hz  <--- (真实动作频率)")
    print("=" * 45)