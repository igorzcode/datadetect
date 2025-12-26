"""
DataDetect: Custom object detection with datamosh/glitch effects.

Usage:
    python main.py

Controls:
    Q     = Quit
    R     = Reset learned object
    +/=   = Increase detection threshold
    -/_   = Decrease detection threshold
"""

import sys
import time
import threading
import cv2
import tkinter as tk
from tkinter import filedialog

from camera import Camera
from model import ObjectMatcher
from effects import GlitchEngine
from ui import draw_detections, draw_status, show_loading_screen
from config import THRESHOLD_STEP, CONFIRM_FRAMES


WINDOW_NAME = "DataDetect"


def select_images_gui() -> list[str]:
    """Open file dialog to select 3 reference images."""
    root = tk.Tk()
    root.withdraw()

    files = filedialog.askopenfilenames(
        title="Select 3 Reference Images of Your Object",
        filetypes=[
            ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"),
            ("All files", "*.*")
        ]
    )

    root.destroy()
    return list(files)


class DetectionThread:
    """Runs object detection in background thread for smooth FPS."""

    def __init__(self, matcher: ObjectMatcher):
        self.matcher = matcher
        self.frame = None
        self.detections = []
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.running:
            frame = None
            with self.lock:
                if self.frame is not None:
                    frame = self.frame.copy()
                    self.frame = None

            if frame is not None and self.matcher.template is not None:
                detections = self.matcher.detect(frame)
                with self.lock:
                    self.detections = detections
            else:
                time.sleep(0.01)

    def update_frame(self, frame):
        with self.lock:
            self.frame = frame

    def get_detections(self):
        with self.lock:
            return self.detections.copy()

    def stop(self):
        self.running = False


def main():
    print("=" * 40)
    print("  DataDetect")
    print("=" * 40)
    print()

    # Always start fresh - require new images
    print("Opening file dialog...")
    print("Select 3 reference images of your target object.")
    print()

    image_paths = select_images_gui()
    print(f"Selected {len(image_paths)} images")

    if len(image_paths) != 3:
        print()
        print(f"ERROR: Need exactly 3 images, got {len(image_paths)}")
        print("Please run again and select exactly 3 images.")
        input("Press Enter to exit...")
        sys.exit(1)

    # Initialize components
    print("Loading model...")
    matcher = ObjectMatcher()

    print("Processing reference images...")
    if not matcher.load_reference_images(list(image_paths)):
        print("Failed to load reference images")
        input("Press Enter to exit...")
        sys.exit(1)

    print("Starting camera...")
    glitch = GlitchEngine()

    cv2.namedWindow(WINDOW_NAME)
    show_loading_screen(WINDOW_NAME, "Initializing camera...")
    cv2.waitKey(100)

    with Camera() as cam:
        print(f"Camera ready: {cam.width}x{cam.height}")
        print()
        print("Controls: Q=Quit, R=Reset, +/-=Threshold")
        print()

        # Start detection in background thread
        detector = DetectionThread(matcher)

        # FPS tracking
        fps = 0.0
        frame_times = []
        confirm_count = 0

        while True:
            frame_start = time.time()

            # Capture frame
            ret, frame = cam.read()
            if not ret:
                print("Camera read failed")
                break

            # Send frame to detection thread
            detector.update_frame(frame)

            # Get latest detections
            detections = detector.get_detections()
            detected = len(detections) > 0

            # Confirmation delay before triggering effect
            if detected:
                confirm_count = min(confirm_count + 1, CONFIRM_FRAMES + 1)
            else:
                confirm_count = max(0, confirm_count - 1)

            confirmed = confirm_count >= CONFIRM_FRAMES

            # Update effect intensity
            glitch.update(confirmed)

            # Apply effects
            output = glitch.apply(frame)

            # Draw detections and UI
            if detected:
                output = draw_detections(output, detections)

            output = draw_status(
                output,
                matcher.threshold,
                glitch.intensity,
                matcher.template is not None,
                fps
            )

            # Display
            cv2.imshow(WINDOW_NAME, output)

            # Calculate FPS
            frame_time = time.time() - frame_start
            frame_times.append(frame_time)
            if len(frame_times) > 30:
                frame_times.pop(0)
            fps = 1.0 / (sum(frame_times) / len(frame_times))

            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == ord('Q'):
                break
            elif key == ord('r') or key == ord('R'):
                # Reset and pick new images
                detector.stop()
                matcher.reset()
                glitch.reset()
                confirm_count = 0

                print()
                print("Select new reference images...")
                new_paths = select_images_gui()
                if len(new_paths) == 3:
                    matcher.load_reference_images(list(new_paths))
                    detector = DetectionThread(matcher)
                else:
                    print(f"Need 3 images, got {len(new_paths)}. Keeping old object.")
                    detector = DetectionThread(matcher)

            elif key in (ord('+'), ord('=')):
                matcher.adjust_threshold(THRESHOLD_STEP)
            elif key in (ord('-'), ord('_')):
                matcher.adjust_threshold(-THRESHOLD_STEP)

        detector.stop()

    cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print()
        print("=" * 40)
        print("  ERROR OCCURRED")
        print("=" * 40)
        print(f"Error: {type(e).__name__}: {e}")
        print()
        import traceback
        traceback.print_exc()
        print()
        input("Press Enter to exit...")
        sys.exit(1)
