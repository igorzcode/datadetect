"""
UI overlays and display helpers.
"""

import cv2
import numpy as np
from config import BOX_COLOR, BOX_THICKNESS, FONT_SCALE, FONT_COLOR


def draw_detections(
    frame: np.ndarray,
    detections: list[tuple[int, int, int, int, float]]
) -> np.ndarray:
    """Draw red bounding boxes for all detections."""
    result = frame.copy()

    for x, y, w, h, conf in detections:
        # Bounding box
        cv2.rectangle(result, (x, y), (x + w, y + h), BOX_COLOR, BOX_THICKNESS)

        # Confidence label
        label = f"{conf:.2f}"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, 1)[0]
        cv2.rectangle(
            result,
            (x, y - label_size[1] - 6),
            (x + label_size[0] + 4, y),
            BOX_COLOR,
            -1
        )
        cv2.putText(
            result, label,
            (x + 2, y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            FONT_SCALE, FONT_COLOR, 1
        )

    return result


def draw_status(
    frame: np.ndarray,
    threshold: float,
    intensity: float,
    has_template: bool,
    fps: float
) -> np.ndarray:
    """Draw status overlay in corner."""
    result = frame.copy()
    h, w = frame.shape[:2]

    # Status lines
    lines = [
        f"Threshold: {threshold:.2f} (+/-)",
        f"Effect: {intensity * 100:.0f}%",
        f"FPS: {fps:.1f}",
        "Q=Quit R=Reset"
    ]

    if not has_template:
        lines.insert(0, ">> NO OBJECT LOADED <<")

    # Draw semi-transparent background
    padding = 8
    line_height = 22
    box_h = len(lines) * line_height + padding * 2
    box_w = 200

    overlay = result.copy()
    cv2.rectangle(overlay, (5, 5), (5 + box_w, 5 + box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, result, 0.4, 0, result)

    # Draw text
    y_offset = padding + 18
    for line in lines:
        cv2.putText(
            result, line,
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, FONT_COLOR, 1
        )
        y_offset += line_height

    # Draw intensity bar
    bar_x = w - 30
    bar_h = int((h - 40) * intensity)
    cv2.rectangle(result, (bar_x, 20), (bar_x + 15, h - 20), (50, 50, 50), -1)
    if bar_h > 0:
        bar_top = h - 20 - bar_h
        # Color shifts from green to red as intensity increases
        color = (
            0,
            int(255 * (1 - intensity)),
            int(255 * intensity)
        )
        cv2.rectangle(result, (bar_x, bar_top), (bar_x + 15, h - 20), color, -1)

    return result


def show_loading_screen(window_name: str, message: str):
    """Display a loading/instruction screen."""
    screen = np.zeros((480, 640, 3), dtype=np.uint8)

    # Center text
    lines = message.split('\n')
    y = 200
    for line in lines:
        text_size = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        x = (640 - text_size[0]) // 2
        cv2.putText(screen, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, FONT_COLOR, 2)
        y += 35

    cv2.imshow(window_name, screen)


def file_dialog_instructions() -> str:
    """Return instructions for file selection."""
    return """
OBJECT DETECTION + GLITCH

To start:
1. Prepare 3 images of your target object
2. Close this window
3. Run: python main.py img1.jpg img2.jpg img3.jpg

Or drag-drop images when prompted.

Press any key to continue...
"""
