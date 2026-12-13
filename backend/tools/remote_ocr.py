# -*- coding: utf-8 -*-
"""
云端 GPU 推理客户端：通过 HTTP 批量发送裁剪后的字幕图像到云端（如 Cloud Studio GPU）执行 OCR 识别。
接口与本地 OcrRecogniser 完全兼容，且在云端不可用时自动无缝回退至本地推理。
"""
import time
import cv2
import requests
from backend.tools.hardware_accelerator import HardwareAccelerator
from backend.tools.ocr import OcrRecogniser


def normalize_server_url(url: str) -> str:
    url = (url or "").strip().rstrip("/")
    if url and not url.startswith(("http://", "https://")):
        url = "https://" + url
    return url


def check_cloud_gpu_health(server_url: str, api_key: str = "", timeout: float = 8.0):
    """
    检查云端 GPU 推理服务连通性与硬件信息
    返回: (ok: bool, payload_or_error: dict | str)
    """
    base_url = normalize_server_url(server_url)
    if not base_url:
        return False, "未配置云端推理服务地址"
    headers = {}
    if api_key:
        headers["X-API-Key"] = api_key.strip()
    t0 = time.time()
    try:
        resp = requests.get(f"{base_url}/health", headers=headers, timeout=timeout)
        latency_ms = round((time.time() - t0) * 1000, 1)
        if resp.status_code == 401:
            return False, "API 密钥验证失败 (401 Unauthorized)"
        resp.raise_for_status()
        data = resp.json()
        data["latency_ms"] = latency_ms
        return True, data
    except Exception as e:
        return False, str(e)


class RemoteOcrRecogniser:
    """远程云端 GPU OCR 识别器，与 OcrRecogniser 具有相同的 predict / predict_batch 接口"""

    def __init__(
        self,
        server_url: str,
        lang: str = "ch",
        mode: str = "auto",
        api_key: str = "",
        timeout: float = 60.0,
        max_retries: int = 2,
        hardware_accelerator=None,
    ):
        self.server_url = normalize_server_url(server_url)
        self.lang = lang or "ch"
        self.mode = mode or "auto"
        self.api_key = (api_key or "").strip()
        self.timeout = timeout
        self.max_retries = max_retries
        self.hardware_accelerator = (
            hardware_accelerator if hardware_accelerator is not None else HardwareAccelerator.instance()
        )
        self.session = requests.Session()
        if self.api_key:
            self.session.headers.update({"X-API-Key": self.api_key})
        self.recogniser = None
        self._fallback_ocr = None
        self._use_fallback = False

    def _get_fallback_ocr(self) -> OcrRecogniser:
        if self._fallback_ocr is None:
            self._fallback_ocr = OcrRecogniser(self.hardware_accelerator)
            self._fallback_ocr.recogniser = self._fallback_ocr.init_model()
        return self._fallback_ocr

    def init_model(self):
        """启动时检测云端服务健康状态；若不可达则自动回退本地模型"""
        ok, info = check_cloud_gpu_health(self.server_url, self.api_key, timeout=10.0)
        if ok:
            gpu_name = info.get("gpu_name", "Unknown")
            device = info.get("device", "unknown")
            latency = info.get("latency_ms", 0)
            print(f"[CloudGPU] 已连接云端推理服务: {self.server_url} | 设备: {gpu_name} ({device}) | 延迟: {latency}ms")
            self.recogniser = True
            return self.recogniser
        else:
            print(f"[CloudGPU] 连接云端推理服务失败 ({info})，自动回退到本地推理。")
            self._use_fallback = True
            self.recogniser = self._get_fallback_ocr()
            return self.recogniser

    @staticmethod
    def _encode_jpeg(image) -> bytes:
        ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not ok:
            raise ValueError("Failed to encode image to JPEG")
        return buf.tobytes()

    @staticmethod
    def _convert_response_item(item):
        raw_boxes = item.get("dt_box", [])
        raw_recs = item.get("rec_res", [])
        dt_box = [[(int(p[0]), int(p[1])) for p in box] for box in raw_boxes]
        rec_res = [(str(r[0]), float(r[1])) for r in raw_recs]
        return dt_box, rec_res

    def predict(self, image):
        return self.predict_batch([image])[0]

    def predict_batch(self, images):
        if not images:
            return []
        if self._use_fallback:
            return self._get_fallback_ocr().predict_batch(images)

        files = []
        for idx, img in enumerate(images):
            jpeg_bytes = self._encode_jpeg(img)
            files.append(("images", (f"{idx}.jpg", jpeg_bytes, "image/jpeg")))

        data = {"lang": self.lang, "mode": self.mode}
        last_err = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.session.post(
                    f"{self.server_url}/ocr/batch",
                    files=files,
                    data=data,
                    timeout=self.timeout,
                )
                resp.raise_for_status()
                payload = resp.json()
                results = payload.get("results", [])
                parsed = [self._convert_response_item(item) for item in results]
                while len(parsed) < len(images):
                    parsed.append(([], []))
                return parsed
            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))

        print(f"[CloudGPU] 云端批次推理失败 ({last_err})，自动回退到本地推理。")
        self._use_fallback = True
        return self._get_fallback_ocr().predict_batch(images)
