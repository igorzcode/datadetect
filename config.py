"""
Configuration constants for the object detection + glitch system.
"""

# Camera settings
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Model settings
EMBEDDING_DIM = 576  # MobileNetV3-Small output
INPUT_SIZE = 224     # Model input size

# Detection settings
DEFAULT_THRESHOLD = 0.55  # Cosine similarity threshold
THRESHOLD_MIN = 0.3
THRESHOLD_MAX = 0.95
THRESHOLD_STEP = 0.02
NMS_THRESHOLD = 0.3       # Non-maximum suppression IoU threshold

# Detection confirmation
CONFIRM_FRAMES = 3  # Frames before triggering effect

# Effect settings
EFFECT_RAMP_SPEED = 0.08    # How fast effect ramps up (faster = more responsive)
EFFECT_DECAY_SPEED = 0.04   # How fast effect fades out
MAX_EFFECT_INTENSITY = 1.0
MIN_EFFECT_INTENSITY = 0.0

# Glitch parameters
CHANNEL_OFFSET_MAX = 40      # Max RGB channel displacement in pixels
TEMPORAL_BLEND_FACTOR = 0.8  # Frame feedback strength (ghosting)

# UI settings
BOX_COLOR = (0, 0, 255)      # Red in BGR
BOX_THICKNESS = 2
FONT_SCALE = 0.6
FONT_COLOR = (255, 255, 255)
