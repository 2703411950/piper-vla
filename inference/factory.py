from __future__ import annotations

from .engine_base import EngineBase


def _build_mantis_fast_engine(params: dict) -> EngineBase:
    from .mantis_fast import MantisFastEngine

    return MantisFastEngine(
        model_path=params["model_path"],
        device=params.get("device", "cuda"),
        enable_fast_vlm=params.get("enable_fast_vlm", True),
        default_instruction=params.get(
            "default_instruction",
            "pick up the red cube and place it on the blue plate",
        ),
        input_size=params.get("input_size", 16),
    )


def _build_mantis_engine(params: dict) -> EngineBase:
    from .mantis_engine import MantisEngine

    return MantisEngine(
        model_path=params["model_path"],
        norm_file_path=params["norm_file_path"],
        checkpoint_sub_path=params.get("checkpoint_sub_path", "model.pt"),
        device=params.get("device", "cuda"),
        target_image_size=params.get("target_image_size", 512),
        vae_downsample_f=params.get("vae_downsample_f", 32),
        use_sgl=params.get("use_sgl", True),
    )


def _build_pi05_engine(params: dict) -> EngineBase:
    from .pi05_engine import PI05Engine

    return PI05Engine(
        model_path=params["model_path"],
        device=params.get("device", "cuda"),
        default_instruction=params.get(
            "default_instruction",
            "pick up the red cube and place it on the blue plate",
        ),
        fixed_image_key=params.get("fixed_image_key", "observation.images.fixed"),
        handeye_image_key=params.get("handeye_image_key", "observation.images.handeye"),
        state_key=params.get("state_key", "observation.state"),
    )


ENGINE_BUILDERS = {
    "MantisFastEngine": _build_mantis_fast_engine,
    "MantisEngine": _build_mantis_engine,
    "PI05Engine": _build_pi05_engine,
}


def build_engine(engine_config: dict) -> EngineBase:
    engine_type = engine_config["type"]
    engine_params = engine_config.get("params", {})
    try:
        builder = ENGINE_BUILDERS[engine_type]
    except KeyError as exc:
        supported = ", ".join(sorted(ENGINE_BUILDERS))
        raise ValueError(
            f"Unsupported engine type: {engine_type}. Supported types: {supported}"
        ) from exc
    return builder(engine_params)
