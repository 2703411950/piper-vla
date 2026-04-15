# server_main.py
import argparse
import logging
import sys
from pathlib import Path

import yaml

from inference.factory import build_engine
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
        logger.info("%s benchmark stats: %s", config["engine"].get("type", "engine"), benchmark_stats)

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
