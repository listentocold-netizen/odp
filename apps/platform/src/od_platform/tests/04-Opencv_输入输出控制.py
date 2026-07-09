#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :04-Opencv input output control.py
# @Time      :2026/7/7 10:05:13
# @Project   :ODPlatform

from pathlib import Path
import time

import cv2
from ultralytics import YOLO


MODEL_PATH = Path(__file__).resolve().parent / "train3-20250704-165500-yolo11n-best.pt"

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 90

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


def configure_camera(cap: cv2.VideoCapture) -> tuple[int, int, int]:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = int(cap.get(cv2.CAP_PROP_FPS))
    print(f"Camera params: {actual_width}x{actual_height} @ {actual_fps}")
    return actual_width, actual_height, actual_fps


def resize_for_display(frame):
    if DISPLAY_WIDTH is None or DISPLAY_HEIGHT is None:
        return frame
    return cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT), interpolation=cv2.INTER_AREA)


if __name__ == "__main__":
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model weights not found: {MODEL_PATH}")

    model = YOLO(str(MODEL_PATH))
    cap = open_camera()
    actual_width, actual_height, _actual_fps = configure_camera(cap)

    frame_index = 0
    fps = 0.0
    last_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t_start = time.time()
        results = model(frame, verbose=False)
        t_end = time.time()
        infer_ms = (t_end - t_start) * 1000

        now = time.time()
        elapsed = now - last_time
        if elapsed > 0:
            fps = 1.0 / elapsed
        last_time = now

        annotated_frame = results[0].plot()
        cv2.putText(annotated_frame, f"FPS: {fps:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Infer: {infer_ms:.2f} ms", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Frame: {frame_index}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Size: {actual_width}x{actual_height}", (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        display_frame = resize_for_display(annotated_frame)
        cv2.imshow("YOLO Inference", display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break
        frame_index += 1

    cap.release()
    cv2.destroyAllWindows()
