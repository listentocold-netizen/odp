from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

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
    return {
        "ok": True,
        "model": str(model_path) if model_path else None,
        "allowed_extensions": sorted(ALLOWED_EXTENSIONS),
    }


@app.post("/api/infer/image")
def infer_image(file: UploadFile = File(...)) -> dict[str, Any]:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的图片格式: {suffix or '(none)'}",
        )

    model_path = _resolve_default_model()
    if model_path is None:
        raise HTTPException(
            status_code=503,
            detail="未找到可用模型。请设置 OD_MODEL，或放置模型到 models/trained / models/pretrained。",
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    upload_path = UPLOAD_DIR / f"{uuid4().hex}{suffix}"
    with upload_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    frame_payload: dict[str, Any] = {"detections": [], "frame_url": None}

    def on_frame(evt: FrameEvent) -> None:
        frame_payload["detections"] = evt.detections or []

    run_name = f"web-{time.strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:8]}"
    started = time.perf_counter()
    result = infer_yolo(
        yaml_path=None,
        pipeline_yaml=None,
        cli_args={
            "source": str(upload_path),
            "model": str(model_path),
            "experiment_name": run_name,
            "save": True,
            "show": False,
        },
        beautify=True,
        rename_log=False,
        show_info=False,
        hooks=InferHooks(on_frame=on_frame, progress_interval_frames=1),
    )
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)

    if not result.success:
        raise HTTPException(status_code=500, detail=result.error or "推理失败")

    annotated_path = _find_annotated_image(result.output_dir, upload_path)
    annotated_url = _runs_url(annotated_path) if annotated_path else None

    return {
        "success": True,
        "model": str(model_path),
        "original_filename": file.filename,
        "uploaded_image_url": _runs_url(upload_path),
        "annotated_image_url": annotated_url,
        "detections": frame_payload["detections"],
        "stats": result.stats,
        "elapsed_ms": elapsed_ms,
        "output_dir": str(result.output_dir),
    }


def _resolve_default_model() -> Path | None:
    env_model = os.getenv("OD_MODEL")
    if env_model:
        p = Path(env_model)
        return p if p.is_absolute() else REPO_ROOT / p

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

