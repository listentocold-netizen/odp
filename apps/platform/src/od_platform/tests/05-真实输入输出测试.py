#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :05-real input output test.py
# @Project   :ODPlatform

from pathlib import Path
import time

import cv2
from ultralytics import YOLO


MODEL_PATH = Path(__file__).resolve().parent / "train3-20250704-165500-yolo11n-best.pt"

# Input control. These are requests to the camera hardware, not guarantees.
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 90

# Output control. Set both to None to keep the original display size.
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720

CAMERA_BACKENDS = [
    ("MSMF", cv2.CAP_MSMF),
    ("DSHOW", cv2.CAP_DSHOW),
    ("ANY", cv2.CAP_ANY),
]


def open_camera(max_index: int = 5) -> cv2.VideoCapture:
    for backend_name, backend in CAMERA_BACKENDS:
        for index in range(max_index + 1):
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                print(f"Opened camera index {index} with backend {backend_name}")
                return cap
            cap.release()

    raise RuntimeError(
        f"Unable to open camera index 0-{max_index}. "
        "Check camera permission, whether another app is using it, or try a USB camera."
    )


def configure_camera(cap: cv2.VideoCapture) -> tuple[int, int, float, int]:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if actual_width != CAMERA_WIDTH or actual_height != CAMERA_HEIGHT:
        print(
            f"Resolution request not fully applied: expected "
            f"{CAMERA_WIDTH}x{CAMERA_HEIGHT}, got {actual_width}x{actual_height}"
        )
    if actual_fps > 0 and actual_fps < CAMERA_FPS:
        print(
            f"FPS request not fully applied: expected {CAMERA_FPS}, "
            f"reported {actual_fps:.1f}"
        )

    print("=" * 40)
    print("Input source info")
    print("=" * 40)
    print(f"Resolution:       {actual_width}x{actual_height}")
    print(f"Reported FPS:     {actual_fps:.1f}")
    if total_frames > 0:
        duration = total_frames / actual_fps if actual_fps > 0 else 0
        print(f"Total frames:     {total_frames}")
        print(f"Video duration:   {duration:.1f} s")
    print("=" * 40)

    return actual_width, actual_height, actual_fps, total_frames


def resize_for_display(frame):
    if DISPLAY_WIDTH is None or DISPLAY_HEIGHT is None:
        return frame
    return cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT), interpolation=cv2.INTER_LINEAR)


if __name__ == "__main__":
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model weights not found: {MODEL_PATH}")

    model = YOLO(str(MODEL_PATH))
    cap = open_camera()
    actual_width, actual_height, _actual_fps, _total_frames = configure_camera(cap)

    frame_index = 0
    loop_fps = 0.0
    last_loop_time = time.time()

    total_infer_ms = 0.0
    start_time = time.time()

    camera_frame_count = 0
    camera_fps_timer = time.time()
    real_camera_fps = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        camera_frame_count += 1
        elapsed = time.time() - camera_fps_timer
        if elapsed >= 1.0:
            real_camera_fps = camera_frame_count / elapsed
            camera_frame_count = 0
            camera_fps_timer = time.time()

        t_start = time.time()
        results = model(frame, verbose=False)
        t_end = time.time()

        infer_ms = (t_end - t_start) * 1000
        total_infer_ms += infer_ms

        loop_elapsed = t_end - last_loop_time
        if loop_elapsed > 0:
            loop_fps = 1.0 / loop_elapsed
        last_loop_time = t_end

        annotated_frame = results[0].plot()
        cv2.putText(annotated_frame, f"Loop FPS:   {loop_fps:.1f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Camera FPS: {real_camera_fps:.1f}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Infer:      {infer_ms:.1f} ms",
                    (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Frame:      {frame_index}",
                    (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Size:       {actual_width}x{actual_height}",
                    (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        display_frame = resize_for_display(annotated_frame)
        cv2.imshow("Detection", display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break

        frame_index += 1

    cap.release()
    cv2.destroyAllWindows()

    total_time = time.time() - start_time
    avg_infer_ms = total_infer_ms / frame_index if frame_index > 0 else 0
    avg_fps = frame_index / total_time if total_time > 0 else 0

    print("=" * 40)
    print("Inference task stats")
    print("=" * 40)
    print(f"Processed frames: {frame_index}")
    print(f"Total time:       {total_time:.1f} s")
    print(f"Average loop FPS: {avg_fps:.1f}")
    print(f"Average infer:    {avg_infer_ms:.1f} ms")
    print("=" * 40)
