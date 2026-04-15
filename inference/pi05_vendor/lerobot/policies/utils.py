import logging


def log_model_loading_keys(missing_keys: list[str], unexpected_keys: list[str]) -> None:
    if missing_keys:
        logging.warning("Missing key(s) when loading model: %s", missing_keys)
    if unexpected_keys:
        logging.warning("Unexpected key(s) when loading model: %s", unexpected_keys)
