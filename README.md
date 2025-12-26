# DataDetect

**Real-time custom object detection with datamosh/glitch visual effects.**

Drop 3 reference images of any object → App learns it → Point your webcam → Watch reality glitch out.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![Platform](https://img.shields.io/badge/Platform-Windows-lightgrey.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## Features

- **Custom Object Detection** - Learn any object from just 3 reference images
- **Real-time Processing** - Threaded detection for smooth 25-30 FPS
- **Layered Glitch Effects** - Effects intensify the longer object is detected
- **Fully Offline** - No cloud APIs, runs completely local on CPU
- **One-Click Start** - Just run `start.bat`

## Effects

Effects layer and intensify based on detection duration:

| Intensity | Effects |
|-----------|---------|
| 0-20% | RGB wave split, CRT scanlines |
| 20-40% | VHS noise, tracking errors, ghost trails |
| 40-60% | Block corruption, wave distortion |
| 60-80% | Color bleed, interlacing |
| 80-100% | Pixel sorting, frame tears, digital decay |
| Random | Flash, invert, channel kill, mega shift, smear |

## Quick Start

### Windows

```powershell
# Clone the repo
git clone https://github.com/igorzcode/datadetect.git
cd datadetect

# Run (first time installs dependencies automatically)
start.bat
```

### Manual Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

## Usage

1. **Double-click `start.bat`**
2. **Select 3 reference images** of your target object
3. **Point webcam** at the object
4. **Watch the glitch effects** ramp up!

### Controls

| Key | Action |
|-----|--------|
| `Q` | Quit |
| `R` | Reset - select new object |
| `+` / `=` | Increase detection threshold |
| `-` / `_` | Decrease detection threshold |

## How It Works

1. **Feature Extraction** - MobileNetV3-Small extracts 576-dimensional embeddings from your 3 reference images
2. **Template Averaging** - Embeddings are averaged into a single object template
3. **Grid Detection** - Webcam frames are divided into regions, each compared against the template
4. **Cosine Similarity** - Regions matching above threshold trigger detection
5. **Threaded Processing** - Detection runs in background thread for smooth video
6. **Effect Layering** - Glitch effects stack and intensify based on detection duration

## Configuration

Edit `config.py` to customize:

```python
# Detection
DEFAULT_THRESHOLD = 0.55    # Similarity threshold (lower = more sensitive)
CONFIRM_FRAMES = 3          # Frames before triggering effects

# Effects
EFFECT_RAMP_SPEED = 0.08    # How fast effects intensify
EFFECT_DECAY_SPEED = 0.04   # How fast effects fade
CHANNEL_OFFSET_MAX = 40     # RGB split intensity
```

## Project Structure

```
datadetect/
├── start.bat        # One-click launcher
├── main.py          # Entry point, main loop, threading
├── camera.py        # Webcam capture
├── model.py         # MobileNetV3 feature extraction
├── effects.py       # Glitch/datamosh effects engine
├── ui.py            # Overlays and display
├── config.py        # Configuration constants
└── requirements.txt
```

## Requirements

- Python 3.10+
- Windows 10/11
- Webcam
- ~500MB disk space (for PyTorch)

## Tips

### Detection Not Working?
- Lower the threshold (press `-` multiple times)
- Use clear, well-lit reference images
- Photograph object from similar angles you'll use

### Too Many False Positives?
- Raise the threshold (press `+`)
- Use more distinctive reference images
- Ensure good contrast with background

### Effects Too Intense?
- Edit `EFFECT_RAMP_SPEED` in `config.py`
- Lower `MAX_EFFECT_INTENSITY`

## Tech Stack

- **[OpenCV](https://opencv.org/)** - Camera capture and image processing
- **[PyTorch](https://pytorch.org/)** - Neural network inference
- **[MobileNetV3](https://arxiv.org/abs/1905.02244)** - Lightweight feature extraction

## License

MIT License - feel free to use, modify, and distribute.

## Author

Built for creative coding and real-time visual art experiments.
