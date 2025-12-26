"""
Datamosh / glitch visual effects module.
Creative glitch art effects that intensify with detection.
"""

import cv2
import numpy as np
import random
import math
from config import (
    EFFECT_RAMP_SPEED, EFFECT_DECAY_SPEED,
    MAX_EFFECT_INTENSITY, MIN_EFFECT_INTENSITY,
    CHANNEL_OFFSET_MAX, TEMPORAL_BLEND_FACTOR
)


class GlitchEngine:
    """
    Generates datamosh-style glitch effects.
    Effects layer and intensify based on detection confidence.
    """

    def __init__(self):
        self.intensity = 0.0
        self.prev_frame: np.ndarray | None = None
        self.frozen_blocks: list = []
        self.time = 0
        self.glitch_seed = random.randint(0, 10000)
        self.corrupt_frame: np.ndarray | None = None
        self.scanline_offset = 0

    def update(self, detected: bool):
        """Update effect intensity based on detection state."""
        if detected:
            self.intensity = min(
                MAX_EFFECT_INTENSITY,
                self.intensity + EFFECT_RAMP_SPEED
            )
        else:
            self.intensity = max(
                MIN_EFFECT_INTENSITY,
                self.intensity - EFFECT_DECAY_SPEED
            )
        self.time += 1

    def apply(self, frame: np.ndarray) -> np.ndarray:
        """Apply layered glitch effects based on intensity."""
        if self.intensity < 0.01:
            self.prev_frame = frame.copy()
            return frame

        result = frame.copy()

        # Layer 1: Always active when detected (0.0+)
        result = self._rgb_wave_split(result)
        result = self._scanlines(result)

        # Layer 2: Medium intensity (0.2+)
        if self.intensity > 0.2:
            result = self._vhs_noise(result)
            result = self._temporal_echo(result)

        # Layer 3: Higher intensity (0.4+)
        if self.intensity > 0.4:
            result = self._block_corruption(result)
            result = self._wave_distortion(result)

        # Layer 4: Intense (0.6+)
        if self.intensity > 0.6:
            result = self._color_bleed(result)
            result = self._interlace(result)

        # Layer 5: Maximum chaos (0.8+)
        if self.intensity > 0.8:
            result = self._pixel_sort_glitch(result)
            result = self._frame_tear(result)
            result = self._digital_decay(result)

        # Random glitch spikes
        if random.random() < self.intensity * 0.3:
            result = self._glitch_spike(result)

        self.prev_frame = frame.copy()
        return result

    def _rgb_wave_split(self, frame: np.ndarray) -> np.ndarray:
        """Animated RGB channel separation with wave motion."""
        h, w = frame.shape[:2]

        # Animated offset based on time
        wave = math.sin(self.time * 0.1) * self.intensity
        offset_r = int(CHANNEL_OFFSET_MAX * self.intensity * (1 + wave * 0.5))
        offset_b = int(CHANNEL_OFFSET_MAX * self.intensity * (1 - wave * 0.5))

        if offset_r < 1 and offset_b < 1:
            return frame

        b, g, r = cv2.split(frame)
        result = np.zeros_like(frame)

        # Shift channels with wrapping
        result[:, :, 1] = g  # Green stays

        if offset_r > 0:
            result[:, offset_r:, 2] = r[:, :-offset_r]
            result[:, :offset_r, 2] = r[:, -offset_r:]
        else:
            result[:, :, 2] = r

        if offset_b > 0:
            result[:, :-offset_b, 0] = b[:, offset_b:]
            result[:, -offset_b:, 0] = b[:, :offset_b]
        else:
            result[:, :, 0] = b

        return result

    def _scanlines(self, frame: np.ndarray) -> np.ndarray:
        """CRT-style animated scanlines."""
        h, w = frame.shape[:2]
        result = frame.copy()

        # Scrolling scanlines
        self.scanline_offset = (self.scanline_offset + 2) % 4

        # Create scanline pattern
        for y in range(self.scanline_offset, h, 4):
            if y < h:
                darkness = 0.7 + 0.3 * (1 - self.intensity)
                result[y] = (result[y] * darkness).astype(np.uint8)

        return result

    def _vhs_noise(self, frame: np.ndarray) -> np.ndarray:
        """VHS-style noise bands and tracking errors."""
        h, w = frame.shape[:2]
        result = frame.copy()

        # Random noise bands
        num_bands = int(3 + 7 * self.intensity)
        for _ in range(num_bands):
            if random.random() < 0.5:
                y = random.randint(0, h - 5)
                band_h = random.randint(1, 5)
                noise = np.random.randint(0, int(50 * self.intensity), (band_h, w, 3), dtype=np.uint8)
                y2 = min(y + band_h, h)
                result[y:y2] = cv2.add(result[y:y2], noise[:y2-y])

        # Horizontal shift glitch (tracking error)
        if random.random() < self.intensity * 0.4:
            y = random.randint(0, h - 20)
            shift = random.randint(-30, 30)
            band_h = random.randint(5, 30)
            y2 = min(y + band_h, h)
            if shift > 0:
                result[y:y2, shift:] = result[y:y2, :-shift]
            elif shift < 0:
                result[y:y2, :shift] = result[y:y2, -shift:]

        return result

    def _temporal_echo(self, frame: np.ndarray) -> np.ndarray:
        """Ghost trails from previous frames."""
        if self.prev_frame is None or self.prev_frame.shape != frame.shape:
            return frame

        # Blend with color shift on the ghost
        ghost = self.prev_frame.copy()
        ghost = np.roll(ghost, int(5 * self.intensity), axis=1)  # Offset ghost

        # Tint ghost cyan
        ghost[:, :, 2] = (ghost[:, :, 2] * 0.5).astype(np.uint8)  # Reduce red

        blend = TEMPORAL_BLEND_FACTOR * self.intensity * 0.7
        return cv2.addWeighted(frame, 1.0, ghost, blend, 0)

    def _block_corruption(self, frame: np.ndarray) -> np.ndarray:
        """Corrupt random blocks with various effects."""
        h, w = frame.shape[:2]
        result = frame.copy()

        num_blocks = int(5 + 10 * self.intensity)

        for _ in range(num_blocks):
            if random.random() > 0.6:
                continue

            # Random block
            bw = random.randint(20, 80)
            bh = random.randint(10, 40)
            x = random.randint(0, w - bw)
            y = random.randint(0, h - bh)

            effect = random.choice(['invert', 'shift', 'color', 'repeat', 'black', 'white'])

            if effect == 'invert':
                result[y:y+bh, x:x+bw] = 255 - result[y:y+bh, x:x+bw]
            elif effect == 'shift':
                shift = random.randint(5, 20)
                result[y:y+bh, x+shift:x+bw] = result[y:y+bh, x:x+bw-shift]
            elif effect == 'color':
                color = [random.randint(0, 255) for _ in range(3)]
                overlay = np.full((bh, bw, 3), color, dtype=np.uint8)
                result[y:y+bh, x:x+bw] = cv2.addWeighted(result[y:y+bh, x:x+bw], 0.5, overlay, 0.5, 0)
            elif effect == 'repeat':
                if x + bw * 2 < w:
                    result[y:y+bh, x+bw:x+bw*2] = result[y:y+bh, x:x+bw]
            elif effect == 'black':
                result[y:y+bh, x:x+bw] = 0
            elif effect == 'white':
                result[y:y+bh, x:x+bw] = 255

        return result

    def _wave_distortion(self, frame: np.ndarray) -> np.ndarray:
        """Sine wave displacement effect."""
        h, w = frame.shape[:2]
        result = np.zeros_like(frame)

        # Create displacement map
        amplitude = int(10 * self.intensity)
        frequency = 0.02 + 0.02 * self.intensity
        phase = self.time * 0.1

        for y in range(h):
            offset = int(amplitude * math.sin(frequency * y + phase))
            if offset > 0:
                result[y, offset:] = frame[y, :-offset]
                result[y, :offset] = frame[y, -offset:]
            elif offset < 0:
                result[y, :offset] = frame[y, -offset:]
                result[y, offset:] = frame[y, :-offset]
            else:
                result[y] = frame[y]

        return result

    def _color_bleed(self, frame: np.ndarray) -> np.ndarray:
        """Colors bleeding into adjacent areas."""
        # Heavy blur on one channel
        result = frame.copy()
        channel = random.randint(0, 2)

        blur_amount = int(5 + 10 * self.intensity)
        if blur_amount % 2 == 0:
            blur_amount += 1

        result[:, :, channel] = cv2.GaussianBlur(
            result[:, :, channel],
            (blur_amount, blur_amount),
            0
        )

        # Boost that channel
        result[:, :, channel] = np.clip(result[:, :, channel] * 1.3, 0, 255).astype(np.uint8)

        return result

    def _interlace(self, frame: np.ndarray) -> np.ndarray:
        """Interlacing effect mixing current and previous frame."""
        if self.prev_frame is None or self.prev_frame.shape != frame.shape:
            return frame

        result = frame.copy()
        # Odd lines from previous frame
        result[1::2] = self.prev_frame[1::2]

        return result

    def _pixel_sort_glitch(self, frame: np.ndarray) -> np.ndarray:
        """Glitchy pixel sorting in random bands."""
        h, w = frame.shape[:2]
        result = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        num_bands = int(3 + 5 * self.intensity)

        for _ in range(num_bands):
            y = random.randint(0, h - 10)
            band_h = random.randint(2, 8)

            for row in range(y, min(y + band_h, h)):
                # Sort by brightness
                indices = np.argsort(gray[row])
                if random.random() < 0.5:
                    indices = indices[::-1]

                # Only sort a portion
                start = random.randint(0, w // 2)
                end = random.randint(w // 2, w)
                sorted_indices = np.arange(w)
                sorted_indices[start:end] = indices[start:end]

                result[row] = frame[row, sorted_indices]

        return result

    def _frame_tear(self, frame: np.ndarray) -> np.ndarray:
        """Horizontal tears in the frame."""
        h, w = frame.shape[:2]
        result = frame.copy()

        num_tears = int(2 + 4 * self.intensity)

        for _ in range(num_tears):
            if random.random() > 0.5:
                continue
            y = random.randint(0, h - 1)
            shift = random.randint(-50, 50)

            if shift > 0:
                result[y:, shift:] = result[y:, :-shift]
            elif shift < 0:
                result[y:, :shift] = result[y:, -shift:]

        return result

    def _digital_decay(self, frame: np.ndarray) -> np.ndarray:
        """Digital decay / data corruption effect."""
        result = frame.copy()

        # Reduce color depth
        depth = max(2, int(8 - 6 * self.intensity))
        factor = 256 // (2 ** depth)
        result = (result // factor * factor).astype(np.uint8)

        # Random pixel noise
        if random.random() < self.intensity:
            noise_mask = np.random.random(frame.shape[:2]) < (0.01 * self.intensity)
            noise = np.random.randint(0, 255, (frame.shape[0], frame.shape[1], 3), dtype=np.uint8)
            result[noise_mask] = noise[noise_mask]

        return result

    def _glitch_spike(self, frame: np.ndarray) -> np.ndarray:
        """Random intense glitch spike."""
        h, w = frame.shape[:2]
        result = frame.copy()

        effect = random.choice(['flash', 'invert_all', 'channel_kill', 'mega_shift', 'smear'])

        if effect == 'flash':
            # Brief flash
            flash_color = random.choice([
                (255, 255, 255),
                (255, 0, 0),
                (0, 255, 255),
                (255, 0, 255)
            ])
            overlay = np.full_like(result, flash_color, dtype=np.uint8)
            result = cv2.addWeighted(result, 0.3, overlay, 0.7, 0)

        elif effect == 'invert_all':
            result = 255 - result

        elif effect == 'channel_kill':
            channel = random.randint(0, 2)
            result[:, :, channel] = 0

        elif effect == 'mega_shift':
            shift = random.randint(50, 150) * random.choice([-1, 1])
            result = np.roll(result, shift, axis=1)

        elif effect == 'smear':
            y = random.randint(0, h - 50)
            row = result[y].copy()
            for i in range(50):
                if y + i < h:
                    result[y + i] = row

        return result

    def reset(self):
        """Reset effect state."""
        self.intensity = 0.0
        self.prev_frame = None
        self.frozen_blocks = []
        self.time = 0
        self.corrupt_frame = None
