# inference/engine_base.py
from abc import ABC, abstractmethod
import logging
import torch
import numpy as np

class EngineBase(ABC):
    def __init__(self, model_path: str, device: str = "cuda"):
        self.model_path = model_path
        self.device = device
        self.model = None
        self.is_ready = False
        
        # 配置日志
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(self.__class__.__name__)

    @abstractmethod
    def load_model(self):
        """
        加载模型权重到显存。
        """
        pass

    def warmup(self):
        """
        进行一次空跑，消除 CUDA Lazy Loading 带来的首帧延迟。
        """
        self.logger.info("Warming up engine...")
        try:
            # 构造一个假的输入数据进行一次推理
            dummy_input = self._get_dummy_input()
            self.predict(dummy_input)
            self.is_ready = True
            self.logger.info("Engine warmup completed.")
        except Exception as e:
            self.logger.error(f"Warmup failed: {e}")

    @abstractmethod
    def predict(self, input_data: dict) -> dict:
        """
        同步推理接口。
        :param input_data: 从网络层解包出来的原始字典 
                           {'image': np.array, 'instruction': str, ...}
        :return: {'action': np.array, ...}
        """
        pass
    
    # # --- 为未来预留的接口 ---
    
    # def batch_predict(self, batch_data: list[dict]) -> list[dict]:
    #     """
    #     默认实现是循环调用 predict。
    #     子类可以用 vLLM 或 TensorRT 重写此方法实现真正的 Batch 推理。
    #     """
    #     return [self.predict(data) for data in batch_data]

    def _get_dummy_input(self):
        """子类需实现：返回用于 Warmup 的假数据"""
        raise NotImplementedError