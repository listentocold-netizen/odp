#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :03-Opencv overlay info display.py
# @Time      :2026/7/7 09:45:23
# @Project   :ODPlatform

from pathlib import Path
import time

import cv2
from ultralytics import YOLO


MODEL_PATH = Path(__file__).resolve().parent / "train3-20250704-165500-yolo11n-best.pt"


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


if __name__ == "__main__":
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model weights not found: {MODEL_PATH}")

    model = YOLO(str(MODEL_PATH))
    cap = open_camera()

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
        h, w = frame.shape[:2]

        annotated_frame = results[0].plot()
        cv2.putText(annotated_frame, f"FPS: {fps:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Infer: {infer_ms:.2f} ms", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Frame: {frame_index}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Frame Size: {w}x{h}", (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("YOLO Inference", annotated_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break
        frame_index += 1

    cap.release()
    cv2.destroyAllWindows()
