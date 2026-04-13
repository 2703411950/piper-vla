# server_main.py
import argparse
import logging
import sys
from pathlib import Path

import yaml

from inference.engine_base import EngineBase
from transport.server import HTTPServer


DEFAULT_CONFIG_PATH = Path("config/server_main.yaml")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Start the mantis-fast inference server.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to the YAML config file. Default: {DEFAULT_CONFIG_PATH}",
    )
    return parser.parse_args()


def load_config(config_path: Path) -> dict:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {config_path}")
    return data


def setup_logging(logging_config: dict) -> logging.Logger:
    log_file = Path(logging_config["file"])
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=getattr(logging, logging_config.get("level", "INFO").upper()),
        format=logging_config.get(
            "format",
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        ),
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )
    return logging.getLogger("RobotMain")


def _build_mantis_fast_engine(params: dict) -> EngineBase:
    from inference.mantis_fast import MantisFastEngine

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
    from inference.mantis_engine import MantisEngine

    return MantisEngine(
        model_path=params["model_path"],
        norm_file_path=params["norm_file_path"],
        checkpoint_sub_path=params.get("checkpoint_sub_path", "model.pt"),
        device=params.get("device", "cuda"),
        target_image_size=params.get("target_image_size", 512),
        vae_downsample_f=params.get("vae_downsample_f", 32),
        use_sgl=params.get("use_sgl", True),
    )


ENGINE_BUILDERS = {
    "MantisFastEngine": _build_mantis_fast_engine,
    "MantisEngine": _build_mantis_engine,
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


def main():
    args = parse_args()
    config = load_config(args.config)
    logger = setup_logging(config["logging"])

    engine = build_engine(config["engine"])
    engine.load_model()

    runtime_config = config.get("runtime", {})
    if runtime_config.get("warmup", True):
        engine.warmup()

    benchmark_config = config.get("benchmark", {})
    if benchmark_config.get("enabled", True):
        benchmark_stats = engine.benchmark_dummy(
            warmup=int(benchmark_config.get("warmup", 2)),
            repeats=int(benchmark_config.get("repeats", 5)),
        )
        logger.info("mantis-fast benchmark stats: %s", benchmark_stats)

    if runtime_config.get("skip_server", False):
        logger.info("skip_server=true, exiting after warmup/benchmark.")
        return

    server = HTTPServer(
        port=int(config["server"].get("port", 8000)),
        inference_engine=engine,
    )
    server.run()


if __name__ == "__main__":
    main()
