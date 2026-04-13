# transport/client.py
import logging
from abc import ABC, abstractmethod

import numpy as np
import requests

from inference.factory import build_engine
from .protocol import packb, unpackb

logger = logging.getLogger(__name__)


def _prepare_payload(input_data: dict) -> dict:
    image_main = input_data["rgb_image"]["main"]
    image_wrist = input_data["rgb_image"].get("right")
    instruction = input_data.get("instruction", "")

    if "qpos" in input_data:
        robot_state = input_data["qpos"][:7]
    else:
        robot_state = np.zeros(7, dtype=np.float32)

    image_main = image_main[:, :, [2, 1, 0]]
    if image_wrist is not None:
        image_wrist = image_wrist[:, :, [2, 1, 0]]

    return {
        "image_main": image_main,
        "image_wrist": image_wrist,
        "instruction": instruction,
        "states": robot_state,
    }


class BaseInferenceClient(ABC):
    @abstractmethod
    def predict(self, input_data: dict):
        pass


class HTTPInferenceClient(BaseInferenceClient):
    def __init__(
        self,
        server_url: str,
        proxy_url: str | None = None,
        timeout: float = 100.0,
    ):
        base_url = server_url.rstrip("/")
        if not base_url.endswith("predict"):
            self.url = f"{base_url}/predict"
        else:
            self.url = base_url

        logger.info(f"[Client] Inference URL set to: {self.url}")
        self.session = requests.Session()
        self.session.headers.update({"Content-Type": "application/msgpack"})
        self.timeout = timeout

        if proxy_url:
            proxies = {"http": proxy_url, "https": proxy_url}
            self.session.proxies.update(proxies)
            logger.info(f"[Client] Proxy configured: {proxies}")

    def predict(self, input_data: dict):
        try:
            data_bytes = packb(_prepare_payload(input_data))
            response = self.session.post(
                self.url,
                data=data_bytes,
                timeout=self.timeout,
            )
            if response.status_code == 200:
                return unpackb(response.content)
            logger.error(f"[Client] Server Error: {response.status_code} - {response.text[:100]}")
            return None

        except requests.exceptions.Timeout:
            logger.error("[Client] Request Timed Out!")
            return None
        except requests.exceptions.ConnectionError:
            logger.error("[Client] Connection Failed! Is server running/URL correct?")
            return None
        except Exception as e:
            logger.error(f"[Client] Unknown Error: {e}")
            return None


class LocalInferenceClient(BaseInferenceClient):
    def __init__(self, engine_config: dict, warmup: bool = True):
        self.engine = build_engine(engine_config)
        self.engine.load_model()
        if warmup:
            self.engine.warmup()

    def predict(self, input_data: dict):
        return self.engine.predict(_prepare_payload(input_data))


def create_inference_client(client_config: dict) -> BaseInferenceClient:
    client_type = client_config["type"]
    if client_type == "remote_http":
        return HTTPInferenceClient(
            server_url=client_config["server_url"],
            proxy_url=client_config.get("proxy_url"),
            timeout=float(client_config.get("timeout", 100.0)),
        )
    if client_type == "local_engine":
        return LocalInferenceClient(
            engine_config=client_config["engine"],
            warmup=bool(client_config.get("warmup", True)),
        )
    raise ValueError(
        f"Unsupported inference client type: {client_type}. "
        "Supported types: local_engine, remote_http"
    )


InferenceClient = HTTPInferenceClient
