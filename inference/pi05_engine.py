import json
import logging
import sys
import time
import importlib
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .engine_base import EngineBase

logger = logging.getLogger(__name__)
_VENDORED_LEROBOT_ROOT = Path(__file__).resolve().parent / "pi05_vendor"


class PI05Engine(EngineBase):
    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        default_instruction: str = "pick up the red cube and place it on the blue plate",
        fixed_image_key: str = "observation.images.fixed",
        handeye_image_key: str = "observation.images.handeye",
        state_key: str = "observation.state",
    ):
        super().__init__(model_path, device)
        self.default_instruction = default_instruction
        self.fixed_image_key = fixed_image_key
        self.handeye_image_key = handeye_image_key
        self.state_key = state_key
        self.preprocessor = None
        self.postprocessor = None
        self._policy_chunk_size: int | None = None
        self._policy_action_dim: int | None = None
        self._state_dim: int | None = None
        self._image_features: dict[str, dict[str, Any]] = {}
        self._lerobot_src_path: str | None = None

    def _enable_vendored_lerobot(self) -> None:
        if not _VENDORED_LEROBOT_ROOT.exists():
            raise FileNotFoundError(f"Vendored LeRobot root not found: {_VENDORED_LEROBOT_ROOT}")
        lerobot_src_str = str(_VENDORED_LEROBOT_ROOT)
        if lerobot_src_str not in sys.path:
            sys.path.insert(0, lerobot_src_str)
        self._lerobot_src_path = lerobot_src_str

    def _disable_vendored_lerobot(self) -> None:
        if self._lerobot_src_path and self._lerobot_src_path in sys.path:
            sys.path.remove(self._lerobot_src_path)
        self._lerobot_src_path = None
        for name in list(sys.modules):
            if name == "lerobot" or name.startswith("lerobot."):
                sys.modules.pop(name, None)

    def _import_lerobot_pi05(self):
        self._disable_vendored_lerobot()
        self._enable_vendored_lerobot()
        pi05 = importlib.import_module("lerobot.policies.pi05")
        processor = importlib.import_module("lerobot.processor")
        converters = importlib.import_module("lerobot.processor.converters")
        logger.info("Using vendored PI05 code from %s", _VENDORED_LEROBOT_ROOT)
        return (
            pi05.PI05Config,
            pi05.PI05Policy,
            processor.PolicyProcessorPipeline,
            converters.batch_to_transition,
            converters.transition_to_batch,
            converters.policy_action_to_transition,
            converters.transition_to_policy_action,
        )

    def _load_policy_preprocessor_config(self) -> dict[str, Any]:
        preprocessor_path = Path(self.model_path) / "policy_preprocessor.json"
        if not preprocessor_path.exists():
            raise FileNotFoundError(f"PI05 preprocessor config not found: {preprocessor_path}")
        with preprocessor_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _load_policy_model_config(self) -> dict[str, Any]:
        config_path = Path(self.model_path) / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"PI05 model config not found: {config_path}")
        with config_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _build_policy_config(self, PI05Config):
        raw_config = self._load_policy_model_config()
        valid_fields = {field.name for field in fields(PI05Config)}
        filtered_config = {key: value for key, value in raw_config.items() if key in valid_fields}
        from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature

        filtered_config["input_features"] = {
            key: PolicyFeature(
                type=FeatureType(value["type"]),
                shape=tuple(value["shape"]),
            )
            for key, value in filtered_config.get("input_features", {}).items()
        }
        filtered_config["output_features"] = {
            key: PolicyFeature(
                type=FeatureType(value["type"]),
                shape=tuple(value["shape"]),
            )
            for key, value in filtered_config.get("output_features", {}).items()
        }
        filtered_config["normalization_mapping"] = {
            key: NormalizationMode(value)
            for key, value in filtered_config.get("normalization_mapping", {}).items()
        }
        filtered_config["device"] = self.device
        return PI05Config(**filtered_config)

    def _extract_policy_shapes(self, preprocessor_config: dict[str, Any]) -> None:
        steps = preprocessor_config.get("steps", [])
        features = {}
        for step in steps:
            if step.get("registry_name") == "normalizer_processor":
                features = step.get("config", {}).get("features", {})
                break
        self._image_features = {
            key: value for key, value in features.items() if key.startswith("observation.images.")
        }
        state_feature = features.get(self.state_key, {})
        action_feature = features.get("action", {})
        self._state_dim = int(state_feature.get("shape", [7])[0])
        self._policy_action_dim = int(action_feature.get("shape", [7])[0])

    def load_model(self):
        (
            PI05Config,
            PI05Policy,
            PolicyProcessorPipeline,
            batch_to_transition,
            transition_to_batch,
            policy_action_to_transition,
            transition_to_policy_action,
        ) = self._import_lerobot_pi05()

        logger.info("Loading PI05 model from %s", self.model_path)

        policy_cfg = self._build_policy_config(PI05Config)

        self.model = PI05Policy.from_pretrained(
            self.model_path,
            config=policy_cfg,
        )
        self.model.to(self.device)
        self.model.eval()

        self.preprocessor = PolicyProcessorPipeline.from_pretrained(
            pretrained_model_name_or_path=self.model_path,
            config_filename="policy_preprocessor.json",
            overrides={"device_processor": {"device": self.device}},
            to_transition=batch_to_transition,
            to_output=transition_to_batch,
        )
        self.postprocessor = PolicyProcessorPipeline.from_pretrained(
            pretrained_model_name_or_path=self.model_path,
            config_filename="policy_postprocessor.json",
            overrides={"device_processor": {"device": "cpu"}},
            to_transition=policy_action_to_transition,
            to_output=transition_to_policy_action,
        )

        preprocessor_config = self._load_policy_preprocessor_config()
        self._extract_policy_shapes(preprocessor_config)
        self._policy_chunk_size = int(getattr(self.model.config, "chunk_size", 50))

        logger.info(
            "PI05 ready: state_dim=%s action_dim=%s chunk_size=%s image_keys=%s",
            self._state_dim,
            self._policy_action_dim,
            self._policy_chunk_size,
            sorted(self._image_features),
        )

    def _normalize_image(self, image: Any) -> torch.Tensor:
        if image is None:
            raise ValueError("PI05 requires image input, but received None")
        array = np.asarray(image)
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)
        tensor = torch.from_numpy(array)
        if tensor.ndim != 3:
            raise ValueError(f"PI05 expects 3D image input, got shape={tuple(tensor.shape)}")
        if tensor.shape[0] == 3:
            return tensor.contiguous()
        if tensor.shape[-1] == 3:
            return tensor.permute(2, 0, 1).contiguous()
        raise ValueError(f"PI05 expects image channels in first or last dim, got shape={tuple(tensor.shape)}")

    def _build_state(self, input_data: dict[str, Any]) -> torch.Tensor:
        state_dim = self._state_dim or 7
        state = input_data.get("states", input_data.get("state"))
        if state is None:
            state_array = np.zeros((state_dim,), dtype=np.float32)
        else:
            state_array = np.asarray(state, dtype=np.float32).reshape(-1)
        state_array = state_array[:state_dim]
        if state_array.shape[0] < state_dim:
            pad = np.zeros((state_dim - state_array.shape[0],), dtype=np.float32)
            state_array = np.concatenate([state_array, pad], axis=0)
        return torch.from_numpy(state_array)

    def _build_observation(self, input_data: dict[str, Any]) -> dict[str, Any]:
        instruction = input_data.get("instruction") or self.default_instruction
        observation = {
            self.state_key: self._build_state(input_data),
            "task": instruction,
        }

        image_main = input_data.get("image_main")
        image_wrist = input_data.get("image_wrist")

        if self.fixed_image_key in self._image_features:
            if image_main is None:
                image_main = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            observation[self.fixed_image_key] = self._normalize_image(image_main)
        if self.handeye_image_key in self._image_features:
            if image_wrist is None:
                image_wrist = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            observation[self.handeye_image_key] = self._normalize_image(image_wrist)

        return observation

    @torch.no_grad()
    def predict(self, input_data: dict) -> dict:
        if self.model is None or self.preprocessor is None or self.postprocessor is None:
            raise RuntimeError("PI05 model is not loaded.")

        observation = self._build_observation(input_data)
        logger.info("PI05 predict: keys=%s", sorted(observation))

        start = time.perf_counter()
        processed_observation = self.preprocessor(observation)
        action_tensor = self.model.predict_action_chunk(processed_observation)
        if action_tensor.ndim != 3:
            action_tensor = action_tensor.unsqueeze(0)

        processed_actions = []
        for i in range(action_tensor.shape[1]):
            processed_action = self.postprocessor(action_tensor[:, i, :])
            processed_actions.append(processed_action)
        output_action = torch.stack(processed_actions, dim=1).squeeze(0).detach().cpu().numpy()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        output_action = np.asarray(output_action, dtype=np.float32)
        logger.info(
            "PI05 predict done: action_shape=%s latency=%.2f ms",
            tuple(output_action.shape),
            elapsed_ms,
        )

        return {
            "action": output_action,
            "latency_ms": elapsed_ms,
            "status": "ok",
        }

    def benchmark_dummy(self, warmup: int = 3, repeats: int = 10) -> dict[str, float]:
        logger.info("Benchmarking PI05 with dummy inputs: warmup=%d repeats=%d", warmup, repeats)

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
            logger.info("PI05 benchmark iter=%d latency=%.2f ms", idx, elapsed)

        stats = {
            "mean_ms": float(np.mean(timings)),
            "min_ms": float(np.min(timings)),
            "max_ms": float(np.max(timings)),
            "fps": float(1000.0 / np.mean(timings)),
        }
        logger.info(
            "PI05 benchmark summary: mean=%.2f ms min=%.2f ms max=%.2f ms fps=%.2f",
            stats["mean_ms"],
            stats["min_ms"],
            stats["max_ms"],
            stats["fps"],
        )
        return stats

    def _get_dummy_input(self):
        state_dim = self._state_dim or 7
        return {
            "image_main": np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
            "image_wrist": np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
            "instruction": self.default_instruction,
            "states": np.zeros((state_dim,), dtype=np.float32),
        }


__all__ = ["PI05Engine"]
