import logging
import time
from typing import Any

import numpy as np
import torch
from PIL import Image

from ..engine_base import EngineBase
from .models.mantis import Mantis

logger = logging.getLogger(__name__)


class MantisFastEngine(EngineBase):
    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        enable_fast_vlm: bool = True,
        default_instruction: str = "pick up the red cube and place it on the blue plate",
        input_size: int = 16,
    ):
        super().__init__(model_path, device)
        self.enable_fast_vlm = enable_fast_vlm
        self.default_instruction = default_instruction
        self.input_size = input_size
        self._state_dim: int | None = None
        self._chunk_size: int | None = None

    def load_model(self):
        logger.info("Loading mantis-fast model from %s", self.model_path)

        self.model = Mantis.from_pretrained(
            self.model_path,
            input_size=self.input_size,
            ignore_mismatched_sizes=True,
        )

        if hasattr(self.model.model, "transformer"):
            del self.model.model.transformer
        if hasattr(self.model.model, "connector"):
            del self.model.model.connector

        self.model.to(self.device)
        self.model.eval()
        self.model.enable_fast_inference(fast_vlm=self.enable_fast_vlm)

        self._state_dim = int(getattr(self.model.config, "max_state_dim", 32) or 32)
        self._chunk_size = int(getattr(self.model.config, "chunk_size", 32) or 32)

        logger.info(
            "mantis-fast ready: state_dim=%s chunk_size=%s fast_vlm=%s",
            self._state_dim,
            self._chunk_size,
            self.enable_fast_vlm,
        )

    def _to_pil(self, image: np.ndarray | Image.Image) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        return Image.fromarray(image).convert("RGB")

    def _build_image_list(self, input_data: dict[str, Any]) -> list[list[Image.Image]]:
        images: list[Image.Image] = []
        if "image_main" in input_data and input_data["image_main"] is not None:
            images.append(self._to_pil(input_data["image_main"]))
        if "image_wrist" in input_data and input_data["image_wrist"] is not None:
            images.append(self._to_pil(input_data["image_wrist"]))
        if not images:
            images.append(self._to_pil(np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)))
        return [images]

    def _build_states(self, input_data: dict[str, Any]) -> torch.Tensor:
        state_dim = self._state_dim or 32
        states = input_data.get("states")
        if states is None:
            return torch.zeros((1, state_dim), dtype=torch.float32, device=self.device)

        tensor = torch.as_tensor(np.array(states, copy=True), dtype=torch.float32, device=self.device)
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        tensor = tensor[:, :state_dim]
        if tensor.shape[-1] < state_dim:
            pad = torch.zeros((tensor.shape[0], state_dim - tensor.shape[-1]), dtype=tensor.dtype, device=tensor.device)
            tensor = torch.cat([tensor, pad], dim=-1)
        return tensor

    @torch.no_grad()
    def predict(self, input_data: dict) -> dict:
        if self.model is None:
            raise RuntimeError("Model is not loaded.")

        instruction = input_data.get("instruction") or self.default_instruction
        image_list = self._build_image_list(input_data)
        states = self._build_states(input_data)

        logger.info(
            "mantis-fast predict: instruction=%r images=%d state_shape=%s",
            instruction,
            len(image_list[0]),
            tuple(states.shape),
        )

        start = time.perf_counter()
        output_action = self.model.sample_actions_fast(
            caption=instruction,
            input_images=image_list,
            num_images_per_prompt=1,
            states=states,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        output_action = np.asarray(output_action, dtype=np.float32)

        logger.info(
            "mantis-fast predict done: action_shape=%s latency=%.2f ms",
            tuple(output_action.shape),
            elapsed_ms,
        )

        return {
            "action": output_action,
            "latency_ms": elapsed_ms,
            "status": "ok",
        }

    def benchmark_dummy(self, warmup: int = 3, repeats: int = 10) -> dict[str, float]:
        logger.info("Benchmarking mantis-fast with dummy inputs: warmup=%d repeats=%d", warmup, repeats)

        for _ in range(warmup):
            self.predict(self._get_dummy_input())

        timings = []
        for idx in range(repeats):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.perf_counter()
            self.predict(self._get_dummy_input())
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000.0
            timings.append(elapsed)
            logger.info("mantis-fast benchmark iter=%d latency=%.2f ms", idx, elapsed)

        stats = {
            "mean_ms": float(np.mean(timings)),
            "min_ms": float(np.min(timings)),
            "max_ms": float(np.max(timings)),
            "fps": float(1000.0 / np.mean(timings)),
        }
        logger.info(
            "mantis-fast benchmark summary: mean=%.2f ms min=%.2f ms max=%.2f ms fps=%.2f",
            stats["mean_ms"],
            stats["min_ms"],
            stats["max_ms"],
            stats["fps"],
        )
        return stats

    def _get_dummy_input(self):
        state_dim = self._state_dim or 32
        return {
            "image_main": np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8),
            "image_wrist": np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8),
            "instruction": self.default_instruction,
            "states": np.zeros((state_dim,), dtype=np.float32),
        }


__all__ = ["MantisFastEngine"]
