# -*- coding: utf-8 -*-
"""
Video Subtitle Extractor - 云端 GPU 推理后端服务 (适配 Tencent Cloud Studio / 任意 Linux GPU 服务器)

启动方式:
    bash cloud_server/start_cloudstudio.sh
或直接运行:
    uvicorn server:app --host 0.0.0.0 --port 8000 --workers 1
"""
import os
import time
import threading
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import paddle
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from paddleocr import PaddleOCR

# 如果本地已有模型目录，则跳过 PaddleX 联网源检查以加速启动
REPO_V5_MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend", "models", "V5"))
if os.path.isdir(REPO_V5_MODEL_DIR):
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

API_KEY = os.environ.get("VSE_API_KEY", "").strip()
DEFAULT_LANG = os.environ.get("VSE_DEFAULT_LANG", "ch").strip()
DEFAULT_MODE = os.environ.get("VSE_DEFAULT_MODE", "auto").strip()
DEFAULT_REC_BATCH = int(os.environ.get("VSE_REC_BATCH_SIZE", "16"))

LATIN_LANG = {
    'af', 'az', 'bs', 'cs', 'cy', 'da', 'de', 'es', 'et', 'fr', 'ga', 'hr',
    'hu', 'id', 'is', 'it', 'ku', 'la', 'lt', 'lv', 'mi', 'ms', 'mt', 'nl',
    'no', 'oc', 'pi', 'pl', 'pt', 'ro', 'rs_latin', 'sk', 'sl', 'sq', 'sv',
    'sw', 'tl', 'tr', 'uz', 'vi', 'latin', 'german', 'french',
    'fi', 'eu', 'gl', 'lb', 'rm', 'ca', 'qu',
}
ARABIC_LANG = {'ar', 'fa', 'ug', 'ur', 'ps', 'sd', 'bal'}
CYRILLIC_LANG = {
    'ru', 'rs_cyrillic', 'be', 'bg', 'uk', 'mn', 'abq', 'ady', 'kbd', 'ava',
    'dar', 'inh', 'che', 'lbe', 'lez', 'tab', 'cyrillic',
    'sr', 'kk', 'ky', 'tg', 'mk', 'tt', 'cv', 'ba', 'mhr', 'mo',
    'udm', 'kv', 'os', 'bua', 'xal', 'tyv', 'sah', 'kaa',
}
DEVANAGARI_LANG = {
    'hi', 'mr', 'ne', 'bh', 'mai', 'ang', 'bho', 'mah', 'sck', 'new', 'gom',
    'sa', 'bgc', 'devanagari',
}


def _detect_gpu_info() -> Dict:
    has_cuda = False
    gpu_name = "CPU"
    try:
        if paddle.is_compiled_with_cuda() and len(paddle.static.cuda_places()) > 0:
            has_cuda = True
            try:
                props = paddle.device.cuda.get_device_properties(0)
                gpu_name = getattr(props, "name", "CUDA GPU")
            except Exception:
                gpu_name = "CUDA GPU"
    except Exception:
        has_cuda = False
    return {
        "has_cuda": has_cuda,
        "device": "gpu:0" if has_cuda else "cpu",
        "gpu_name": gpu_name,
        "paddle_version": paddle.__version__,
    }


def _read_model_name_from_yaml(model_dir: str) -> Optional[str]:
    yaml_path = os.path.join(model_dir, "inference.yml")
    if not os.path.exists(yaml_path):
        return None
    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            in_global = False
            for line in f:
                stripped = line.strip()
                if stripped == "Global:":
                    in_global = True
                    continue
                if in_global:
                    if stripped.startswith("model_name:"):
                        return stripped.split(":", 1)[1].strip().strip('"').strip("'")
                    if stripped and not stripped.startswith(" ") and stripped.endswith(":"):
                        break
    except Exception:
        pass
    return None


def _resolve_local_v5_models(lang: str, mode: str) -> Optional[Tuple[str, str, Optional[str], Optional[str]]]:
    """如果云端存在仓库自带的 backend/models/V5 模型，直接加载本地模型；否则返回 None 让 PaddleOCR 自动下载"""
    if not os.path.isdir(REPO_V5_MODEL_DIR):
        return None

    if mode == "fast":
        det_dir = os.path.join(REPO_V5_MODEL_DIR, "PP-OCRv5_mobile_det_infer")
        if not os.path.isdir(det_dir):
            det_dir = os.path.join(REPO_V5_MODEL_DIR, "PP-OCRv5_server_det_infer")
    else:
        det_dir = os.path.join(REPO_V5_MODEL_DIR, "PP-OCRv5_server_det_infer")
    if not os.path.isdir(det_dir):
        return None

    rec_name_map = {
        "ch": "PP-OCRv5_server_rec_infer",
        "chinese_cht": "PP-OCRv5_server_rec_infer",
        "japan": "PP-OCRv5_server_rec_infer",
        "en": "PP-OCRv5_server_rec_infer",
        "korean": "korean_PP-OCRv5_mobile_rec_infer",
        "th": "th_PP-OCRv5_mobile_rec_infer",
        "el": "el_PP-OCRv5_mobile_rec_infer",
        "ta": "ta_PP-OCRv5_mobile_rec_infer",
        "te": "te_PP-OCRv5_mobile_rec_infer",
    }
    if mode == "fast" and lang in ("ch", "chinese_cht", "en", "japan"):
        rec_dir = os.path.join(REPO_V5_MODEL_DIR, "PP-OCRv5_mobile_rec_infer")
        if os.path.isdir(rec_dir):
            return det_dir, rec_dir, _read_model_name_from_yaml(det_dir), _read_model_name_from_yaml(rec_dir)

    rec_folder = rec_name_map.get(lang)
    if rec_folder is None:
        if lang in LATIN_LANG:
            rec_folder = "latin_PP-OCRv5_mobile_rec_infer"
        elif lang in ARABIC_LANG:
            rec_folder = "arabic_PP-OCRv5_mobile_rec_infer"
        elif lang in CYRILLIC_LANG:
            rec_folder = "cyrillic_PP-OCRv5_mobile_rec_infer"
        elif lang in DEVANAGARI_LANG:
            rec_folder = "devanagari_PP-OCRv5_mobile_rec_infer"
        else:
            rec_folder = "PP-OCRv5_server_rec_infer"

    rec_dir = os.path.join(REPO_V5_MODEL_DIR, rec_folder)
    if not os.path.isdir(rec_dir):
        return None
    return det_dir, rec_dir, _read_model_name_from_yaml(det_dir), _read_model_name_from_yaml(rec_dir)


def _y_round(y: int) -> int:
    y_min = y + 10 - y % 10
    y_max = y - y % 10
    return y_min if abs(y - y_min) < abs(y - y_max) else y_max


def _parse_single_result(res) -> Dict:
    dt_polys = res.get("dt_polys", [])
    rec_texts = res.get("rec_texts", [])
    rec_scores = res.get("rec_scores", [])

    if len(dt_polys) == 0:
        return {"dt_box": [], "rec_res": []}

    dt_box = []
    coordinate_list = []
    for poly in dt_polys:
        points = [[int(p[0]), int(p[1])] for p in poly]
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        coordinate_list.append([min(xs), max(xs), min(ys), max(ys)])
        dt_box.append(points)

    rec_res = [[str(text), float(score)] for text, score in zip(rec_texts, rec_scores)]

    lines = []
    for coord in coordinate_list:
        rounded_y = _y_round(coord[2])
        if not any(abs(rounded_y - line_y) <= 10 for line_y in lines):
            lines.append(rounded_y)
    lines.sort()

    for coord in coordinate_list:
        for line_y in lines:
            if abs(line_y - _y_round(coord[2])) <= 10:
                coord[2] = line_y

    ranked = sorted(zip(coordinate_list, rec_res, dt_box), key=lambda x: (x[0][2], x[0][0]))
    sorted_dt_box = []
    sorted_rec_res = []
    for coord, rec, _ in ranked:
        xmin, xmax, ymin, ymax = coord
        sorted_dt_box.append([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]])
        sorted_rec_res.append(rec)

    return {"dt_box": sorted_dt_box, "rec_res": sorted_rec_res}


class CloudOcrEngine:
    """管理云端 GPU 上的 PaddleOCR 模型实例（按 (lang, mode) 缓存，线程安全）"""

    def __init__(self):
        self.gpu_info = _detect_gpu_info()
        self.models: Dict[Tuple[str, str], PaddleOCR] = {}
        self.lock = threading.Lock()

    def get_model(self, lang: str, mode: str) -> PaddleOCR:
        key = (lang or "ch", mode or "auto")
        if key in self.models:
            return self.models[key]

        # 避免同时缓存过多语言模型占满显存，最多保留 2 组
        if len(self.models) >= 2:
            oldest_key = next(iter(self.models))
            del self.models[oldest_key]
            if self.gpu_info["has_cuda"]:
                try:
                    paddle.device.cuda.empty_cache()
                except Exception:
                    pass

        kwargs = dict(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            text_rec_score_thresh=0,
            text_recognition_batch_size=DEFAULT_REC_BATCH,
            device=self.gpu_info["device"],
        )

        local_models = _resolve_local_v5_models(key[0], key[1])
        if local_models is not None:
            det_dir, rec_dir, det_name, rec_name = local_models
            kwargs["text_detection_model_dir"] = det_dir
            kwargs["text_recognition_model_dir"] = rec_dir
            if det_name:
                kwargs["text_detection_model_name"] = det_name
            if rec_name:
                kwargs["text_recognition_model_name"] = rec_name
        else:
            # 独立部署在 Cloud Studio 时，自动使用 PaddleOCR 3.x 官方 PP-OCRv5 模型
            kwargs["ocr_version"] = "PP-OCRv5"
            if key[0] in ("ch", "chinese_cht", "en", "japan"):
                if key[1] == "fast":
                    kwargs["text_detection_model_name"] = "PP-OCRv5_mobile_det"
                    kwargs["text_recognition_model_name"] = "PP-OCRv5_mobile_rec"
                else:
                    kwargs["text_detection_model_name"] = "PP-OCRv5_server_det"
                    kwargs["text_recognition_model_name"] = "PP-OCRv5_server_rec"
            else:
                kwargs["lang"] = key[0]

        print(f"[CloudOCR] Loading model lang={key[0]}, mode={key[1]}, device={self.gpu_info['device']}...")
        model = PaddleOCR(**kwargs)
        self.models[key] = model
        return model

    def predict_batch(self, images: List[np.ndarray], lang: str, mode: str) -> List[Dict]:
        with self.lock:
            model = self.get_model(lang, mode)
            results = list(model.predict_iter(images))
            parsed = [_parse_single_result(res) for res in results]
            while len(parsed) < len(images):
                parsed.append({"dt_box": [], "rec_res": []})
            return parsed


engine = CloudOcrEngine()
app = FastAPI(title="Video Subtitle Extractor Cloud GPU Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _warmup_on_startup():
    if os.environ.get("VSE_PRELOAD", "1") == "1":
        try:
            with engine.lock:
                model = engine.get_model(DEFAULT_LANG, DEFAULT_MODE)
                # 预热一次 CUDA kernel，消除首次请求冷启动延迟
                dummy = np.zeros((64, 320, 3), dtype=np.uint8)
                list(model.predict_iter(dummy))
            print(f"[CloudOCR] Warmup complete on {engine.gpu_info['gpu_name']} ({engine.gpu_info['device']})")
        except Exception as e:
            print(f"[CloudOCR] Warmup skipped due to error: {e}")


def _verify_api_key(x_api_key: Optional[str]):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


@app.get("/health")
def health(x_api_key: Optional[str] = Header(default=None)):
    _verify_api_key(x_api_key)
    return {
        "status": "ok",
        "service": "video-subtitle-extractor-cloud-gpu",
        **engine.gpu_info,
        "loaded_models": [f"{lang}:{mode}" for (lang, mode) in engine.models.keys()],
        "auth_required": bool(API_KEY),
    }


@app.post("/ocr/batch")
async def ocr_batch(
    images: List[UploadFile] = File(...),
    lang: str = Form(default="ch"),
    mode: str = Form(default="auto"),
    x_api_key: Optional[str] = Header(default=None),
):
    _verify_api_key(x_api_key)
    if not images:
        return {"results": [], "elapsed_ms": 0}

    t0 = time.time()
    decoded_imgs: List[np.ndarray] = []
    valid_indices: List[int] = []
    for idx, upload in enumerate(images):
        raw = await upload.read()
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            decoded_imgs.append(img)
            valid_indices.append(idx)

    final_results = [{"dt_box": [], "rec_res": []} for _ in range(len(images))]
    if decoded_imgs:
        batch_out = engine.predict_batch(decoded_imgs, lang=lang, mode=mode)
        for orig_idx, pred in zip(valid_indices, batch_out):
            final_results[orig_idx] = pred

    elapsed_ms = round((time.time() - t0) * 1000, 1)
    return {
        "results": final_results,
        "count": len(final_results),
        "elapsed_ms": elapsed_ms,
        "device": engine.gpu_info["device"],
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("server:app", host="0.0.0.0", port=port, workers=1)
