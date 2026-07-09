from pathlib import Path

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

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)
        annotated_frame = results[0].plot()
        cv2.imshow("YOLO Inference", annotated_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
