from __future__ import annotations

import os
import json
import shutil
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import uuid4

import yaml
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles


REPO_ROOT = Path(__file__).resolve().parents[3]
PLATFORM_SRC = REPO_ROOT / "apps" / "platform" / "src"
if str(PLATFORM_SRC) not in sys.path:
    sys.path.insert(0, str(PLATFORM_SRC))

from od_platform.common.paths import MODELS_DIR, RUNS_DIR  # noqa: E402
from od_platform.inference import FrameEvent, InferHooks, infer_yolo  # noqa: E402


APP_DIR = Path(__file__).resolve().parents[1]
FRONTEND_DIR = REPO_ROOT / "apps" / "web-frontend"
UPLOAD_DIR = RUNS_DIR / "web_uploads"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
TN5000_MODEL_NAME = "tn5000_yolo11n_baseline-20260708-170552-yolo11n.pt-best.pt"
TN5000_DATASET_YAML = REPO_ROOT / "TN5000.yaml"
TN5000_INFER_YAML = REPO_ROOT / "infer.yaml"
TN5000_PIPELINE_YAML = REPO_ROOT / "infer_pipeline_TN.yaml"
TN5000_AUDIT_CONTRACT = REPO_ROOT / "odp_audit.json"
PREDICT_PARAM_KEYS = ("conf", "iou", "imgsz", "max_det", "classes")
MAX_BATCH_FILES = 200

app = FastAPI(title="ODPlatform TN5000 Web Inference")
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
app.mount("/artifacts", StaticFiles(directory=RUNS_DIR), name="artifacts")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "infer.html")


@app.get("/infer")
def infer_page() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "infer.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    model_path = _resolve_default_model()
    dataset_meta = _load_dataset_meta()
    infer_defaults = _load_infer_defaults()
    class_check = _check_class_contract(model_path, dataset_meta)
    return {
        "ok": model_path is not None and class_check["ok"],
        "model": str(model_path) if model_path else None,
        "model_name": model_path.name if model_path else None,
        "dataset": dataset_meta,
        "infer": {k: infer_defaults.get(k) for k in PREDICT_PARAM_KEYS},
        "audit_contract": _load_audit_contract_summary(),
        "class_contract": class_check,
        "allowed_extensions": sorted(ALLOWED_EXTENSIONS),
    }


@app.post("/api/infer/image")
def infer_image(file: UploadFile = File(...)) -> dict[str, Any]:
    context = _build_infer_context()
    upload_path = _save_upload_file(file)
    image_check = _validate_image_readable(upload_path)
    if not image_check["ok"]:
        _raise_error(
            400,
            "IMAGE_UNREADABLE",
            "图片无法读取，请确认文件没有损坏，且确实是 JPG/PNG/BMP 图像。",
            image=image_check,
        )
    return _run_single_image_infer(file.filename, upload_path, context)


@app.post("/api/infer/folder")
def infer_folder(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    if not files:
        _raise_error(400, "EMPTY_FOLDER", "没有收到可检测的图片文件。")
    if len(files) > MAX_BATCH_FILES:
        _raise_error(
            400,
            "TOO_MANY_FILES",
            f"单次最多支持 {MAX_BATCH_FILES} 张图片，请拆分文件夹后重试。",
            max_files=MAX_BATCH_FILES,
            received=len(files),
        )

    context = _build_infer_context()
    started = time.perf_counter()
    items: list[dict[str, Any]] = []

    for file in files:
        original_name = file.filename or "unknown"
        suffix = Path(original_name).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            items.append(_file_error(original_name, "UNSUPPORTED_IMAGE_FORMAT", "不支持的图片格式。"))
            continue

        try:
            upload_path = _save_upload_file(file)
            image_check = _validate_image_readable(upload_path)
            if not image_check["ok"]:
                items.append(_file_error(original_name, "IMAGE_UNREADABLE", "图片无法读取。"))
                continue
            items.append(_run_single_image_infer(original_name, upload_path, context))
        except HTTPException as exc:
            items.append(_file_error(original_name, _error_code(exc.detail), _error_message(exc.detail)))
        except Exception as exc:
            items.append(_file_error(original_name, "INFER_FAILED", str(exc)))

    ok_items = [item for item in items if item.get("success")]
    failed_items = [item for item in items if not item.get("success")]
    detection_items = [item for item in ok_items if item.get("has_detections")]
    return {
        "success": bool(ok_items),
        "mode": "folder",
        "message": f"完成 {len(ok_items)} 张，失败 {len(failed_items)} 张",
        "total": len(items),
        "processed": len(ok_items),
        "failed": len(failed_items),
        "with_detections": len(detection_items),
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
        "items": items,
    }


def _build_infer_context() -> dict[str, Any]:
    model_path = _resolve_default_model()
    if model_path is None:
        _raise_error(
            503,
            "MODEL_NOT_FOUND",
            "未找到可用模型。请设置 OD_MODEL，或放置 TN5000 权重到仓库根目录。",
        )

    dataset_meta = _load_dataset_meta()
    class_check = _check_class_contract(model_path, dataset_meta)
    if not class_check["ok"]:
        _raise_error(
            409,
            "CLASS_CONTRACT_MISMATCH",
            "模型类别与页面类别配置不一致，请检查 TN5000.yaml 与 infer_pipeline_TN.yaml。",
            class_check=class_check,
        )

    return {"model_path": model_path, "dataset_meta": dataset_meta, "class_check": class_check}


def _save_upload_file(file: UploadFile) -> Path:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        _raise_error(
            400,
            "UNSUPPORTED_IMAGE_FORMAT",
            f"不支持的图片格式: {suffix or '(none)'}。请上传 JPG、PNG 或 BMP 图像。",
            allowed_extensions=sorted(ALLOWED_EXTENSIONS),
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    upload_path = UPLOAD_DIR / f"{uuid4().hex}{suffix}"
    with upload_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    return upload_path


def _run_single_image_infer(
    original_filename: str | None,
    upload_path: Path,
    context: dict[str, Any],
) -> dict[str, Any]:
    model_path: Path = context["model_path"]
    dataset_meta: dict[str, Any] = context["dataset_meta"]
    class_check: dict[str, Any] = context["class_check"]
    frame_payload: dict[str, Any] = {"detections": [], "frame_url": None}

    def on_frame(evt: FrameEvent) -> None:
        frame_payload["detections"] = _enrich_detections(evt.detections or [])

    run_name = f"web-{time.strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:8]}"
    infer_defaults = _load_infer_defaults()
    cli_args = {
        "source": str(upload_path),
        "model": str(model_path),
        "experiment_name": run_name,
        "save": True,
        "show": False,
    }
    for key in PREDICT_PARAM_KEYS:
        if key in infer_defaults and infer_defaults[key] is not None:
            cli_args[key] = infer_defaults[key]

    started = time.perf_counter()
    result = infer_yolo(
        yaml_path=TN5000_INFER_YAML if TN5000_INFER_YAML.exists() else None,
        pipeline_yaml=TN5000_PIPELINE_YAML if TN5000_PIPELINE_YAML.exists() else None,
        cli_args=cli_args,
        beautify=True,
        rename_log=False,
        show_info=False,
        hooks=InferHooks(on_frame=on_frame, progress_interval_frames=1),
    )
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)

    if not result.success:
        err = _classify_infer_error(result.error)
        _raise_error(err["status_code"], err["code"], err["message"], raw_error=result.error)

    annotated_path = _find_annotated_image(result.output_dir, upload_path)
    annotated_url = _runs_url(annotated_path) if annotated_path else None

    detections = frame_payload["detections"]
    return {
        "success": True,
        "has_detections": bool(detections),
        "message": "检测完成" if detections else "未检测到疑似区域",
        "model": str(model_path),
        "model_name": model_path.name,
        "dataset": dataset_meta,
        "class_contract": class_check,
        "infer": {k: cli_args.get(k) for k in PREDICT_PARAM_KEYS},
        "original_filename": original_filename,
        "uploaded_image_url": _runs_url(upload_path),
        "annotated_image_url": annotated_url,
        "detections": detections,
        "stats": result.stats,
        "elapsed_ms": elapsed_ms,
        "output_dir": str(result.output_dir),
    }


def _file_error(filename: str, code: str, message: str) -> dict[str, Any]:
    return {
        "success": False,
        "has_detections": False,
        "original_filename": filename,
        "error": {"code": code, "message": message},
    }


def _error_code(detail: Any) -> str:
    return detail.get("code", "ERROR") if isinstance(detail, dict) else "ERROR"


def _error_message(detail: Any) -> str:
    if isinstance(detail, dict):
        return str(detail.get("message", detail.get("code", "处理失败")))
    return str(detail)


def _resolve_default_model() -> Path | None:
    env_model = os.getenv("OD_MODEL")
    if env_model:
        p = Path(env_model)
        resolved = p if p.is_absolute() else REPO_ROOT / p
        return resolved if resolved.exists() else None

    delivered = REPO_ROOT / TN5000_MODEL_NAME
    if delivered.exists():
        return delivered

    tn_candidates = sorted(
        (MODELS_DIR / "trained").glob("*tn5000*best*.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if tn_candidates:
        return tn_candidates[0]

    candidates = sorted(
        (MODELS_DIR / "trained").glob("*best.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0]

    pretrained = MODELS_DIR / "pretrained" / "yolo11n.pt"
    if pretrained.exists():
        return pretrained
    return None


def _find_annotated_image(output_dir: Path, upload_path: Path) -> Path | None:
    expected = output_dir / f"{upload_path.stem}.jpg"
    if expected.exists():
        return expected
    images = sorted(output_dir.glob("*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)
    return images[0] if images else None


def _runs_url(path: Path) -> str:
    return "/artifacts/" + path.resolve().relative_to(RUNS_DIR.resolve()).as_posix()


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data if isinstance(data, dict) else {}


def _load_infer_defaults() -> dict[str, Any]:
    raw = _read_yaml(TN5000_INFER_YAML)
    return {k: raw.get(k) for k in PREDICT_PARAM_KEYS if k in raw}


def _load_dataset_meta() -> dict[str, Any]:
    raw = _read_yaml(TN5000_DATASET_YAML)
    names_raw = raw.get("names", {}) or {}
    names = {str(k): str(v) for k, v in names_raw.items()}
    label_mapping = _load_label_mapping()
    display_names = {
        class_id: label_mapping.get(
            name,
            label_mapping.get(
                class_id,
                name if name not in {class_id, ""} else f"TN5000 类别 {class_id}",
            ),
        )
        for class_id, name in names.items()
    }
    return {
        "name": raw.get("odp_meta", {}).get("dataset_name", "TN5000"),
        "task": raw.get("odp_meta", {}).get("task", raw.get("task", "detect")),
        "nc": raw.get("nc", len(names)),
        "names": names,
        "display_names": display_names,
        "yaml_path": str(TN5000_DATASET_YAML) if TN5000_DATASET_YAML.exists() else None,
        "pipeline_yaml_path": str(TN5000_PIPELINE_YAML) if TN5000_PIPELINE_YAML.exists() else None,
    }


def _class_display_name(class_id: int, class_name: str) -> str:
    dataset_meta = _load_dataset_meta()
    display_names = dataset_meta.get("display_names", {})
    return display_names.get(str(class_id), class_name or f"TN5000 类别 {class_id}")


def _enrich_detections(detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for det in detections:
        item = dict(det)
        class_id = int(item.get("class_id", -1))
        class_name = str(item.get("class_name", class_id))
        item["raw_class_name"] = class_name
        item["display_name"] = _class_display_name(class_id, class_name)
        enriched.append(item)
    return enriched


def _load_label_mapping() -> dict[str, str]:
    raw = _read_yaml(TN5000_PIPELINE_YAML)
    mapping = raw.get("visualization", {}).get("label_mapping", {}) or {}
    return {str(k): str(v) for k, v in mapping.items()}


def _validate_image_readable(path: Path) -> dict[str, Any]:
    try:
        import cv2

        image = cv2.imread(str(path))
    except Exception as exc:
        return {"ok": False, "path": str(path), "error": str(exc)}
    if image is None:
        return {"ok": False, "path": str(path), "error": "cv2.imread returned None"}
    height, width = image.shape[:2]
    if width <= 0 or height <= 0:
        return {"ok": False, "path": str(path), "error": "invalid image dimensions"}
    return {"ok": True, "path": str(path), "width": width, "height": height}


def _check_class_contract(model_path: Path | None, dataset_meta: dict[str, Any]) -> dict[str, Any]:
    if model_path is None:
        return {
            "ok": False,
            "code": "MODEL_NOT_FOUND",
            "message": "未找到模型，无法检查类别契约。",
        }
    if not model_path.exists():
        return {
            "ok": False,
            "code": "MODEL_FILE_MISSING",
            "message": f"模型文件不存在: {model_path}",
        }

    try:
        model_names = _load_model_names(str(model_path))
    except Exception as exc:
        return {
            "ok": False,
            "code": "MODEL_LOAD_FAILED",
            "message": "模型加载失败，无法检查类别配置。",
            "raw_error": str(exc),
        }
    dataset_names = dataset_meta.get("names", {}) or {}
    display_names = dataset_meta.get("display_names", {}) or {}
    expected_nc = int(dataset_meta.get("nc") or len(dataset_names))

    model_ids = {str(k) for k in model_names.keys()}
    dataset_ids = {str(k) for k in dataset_names.keys()}
    display_ids = {str(k) for k in display_names.keys()}
    expected_ids = {str(i) for i in range(expected_nc)}

    missing_in_model = sorted(expected_ids - model_ids)
    missing_in_dataset = sorted(expected_ids - dataset_ids)
    missing_in_display = sorted(expected_ids - display_ids)
    extra_in_model = sorted(model_ids - expected_ids)

    ok = not (missing_in_model or missing_in_dataset or missing_in_display or extra_in_model)
    message = "模型类别与页面类别配置一致。" if ok else "模型类别与页面类别配置不一致。"
    return {
        "ok": ok,
        "code": "OK" if ok else "CLASS_CONTRACT_MISMATCH",
        "message": message,
        "expected_nc": expected_nc,
        "model_names": {str(k): str(v) for k, v in model_names.items()},
        "dataset_names": dataset_names,
        "display_names": display_names,
        "missing_in_model": missing_in_model,
        "missing_in_dataset": missing_in_dataset,
        "missing_in_display": missing_in_display,
        "extra_in_model": extra_in_model,
    }


@lru_cache(maxsize=8)
def _load_model_names(model_path: str) -> dict[int, str]:
    try:
        from ultralytics import YOLO

        model = YOLO(model_path)
    except Exception as exc:
        raise RuntimeError(str(exc)) from exc
    return {int(k): str(v) for k, v in dict(model.names).items()}


def _classify_infer_error(error: str | None) -> dict[str, Any]:
    raw = error or "推理失败"
    lower = raw.lower()
    device_markers = (
        "cuda",
        "cudnn",
        "gpu",
        "cpu",
        "device",
        "mps",
        "out of memory",
        "memory",
        "torch",
    )
    if any(marker in lower for marker in device_markers):
        return {
            "status_code": 500,
            "code": "INFER_DEVICE_FAILED",
            "message": "GPU/CPU 推理失败，请检查设备、显存/内存和 PyTorch 运行环境。",
        }
    return {
        "status_code": 500,
        "code": "INFER_FAILED",
        "message": "推理失败，请查看后端日志或 odp_audit.json。",
    }


def _raise_error(status_code: int, code: str, message: str, **extra: Any) -> None:
    detail = {"code": code, "message": message}
    detail.update(extra)
    raise HTTPException(status_code=status_code, detail=detail)


def _load_audit_contract_summary() -> dict[str, Any]:
    if not TN5000_AUDIT_CONTRACT.exists():
        return {"available": False, "path": None}
    try:
        with TN5000_AUDIT_CONTRACT.open("r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception as exc:
        return {"available": False, "path": str(TN5000_AUDIT_CONTRACT), "error": str(exc)}
    return {
        "available": True,
        "path": str(TN5000_AUDIT_CONTRACT),
        "mode": raw.get("mode"),
        "config_class": raw.get("config", {}).get("config_class"),
        "result_fields": [
            "success",
            "model",
            "model_name",
            "dataset",
            "infer",
            "uploaded_image_url",
            "annotated_image_url",
            "detections",
            "stats",
            "elapsed_ms",
            "output_dir",
        ],
        "detection_fields": [
            "class_id",
            "class_name",
            "raw_class_name",
            "display_name",
            "confidence",
            "bbox",
        ],
    }
