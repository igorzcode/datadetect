"""
Webcam capture module using OpenCV.
"""

import cv2
import numpy as np
from config import CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT


class Camera:
    """Simple webcam wrapper with frame capture."""

    def __init__(self, index: int = CAMERA_INDEX):
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)  # DirectShow for Windows
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, 30)  # Request 30 FPS
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce latency

        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {index}")

        # Get actual dimensions (may differ from requested)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def read(self) -> tuple[bool, np.ndarray]:
        """Capture a single frame."""
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)  # Mirror for natural feel
        return ret, frame

    def release(self):
        """Release the camera resource."""
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.release()
