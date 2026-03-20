# vlms — Synthetic Egocentric Vision Dataset Generator

Lightweight Python pipeline that turns public POV videos into a labelled egocentric-camera dataset.

## Pipeline

```
URLs → yt-dlp download → OpenCV frame extraction → ego-morph transforms → JPEG + metadata CSV
```

### Ego-morph transforms (applied per frame)

| Stage | What it does |
|-------|-------------|
| **Fisheye** | Barrel distortion via `cv2.undistort` with configurable radial coefficients |
| **Head-bob** | Random small translation + rotation (simulates head motion) |
| **FOV crop** | Centre-crop to 80–95 % of frame (simulates narrower wearable FOV) |
| **Colour jitter** | `torchvision.transforms.ColorJitter` for brightness / contrast / saturation / hue |

All parameters live in `EgoMorphConfig` (a dataclass) — override any subset you want.

## Quick start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Create a URL list (one per line, # comments allowed)
cat > urls.txt <<'EOF'
https://www.youtube.com/watch?v=EXAMPLE_POV_COOKING
https://www.youtube.com/watch?v=EXAMPLE_POV_WORKSHOP
EOF

# 3. Run
python main.py --urls urls.txt --fps 2 --workers 2
```

### CLI flags

| Flag | Default | Description |
|------|---------|-------------|
| `--urls FILE` | built-in list | Text file with one URL per line |
| `--fps N` | `2.0` | Target frame extraction rate |
| `--max-duration N` | `120` | Skip videos longer than N seconds |
| `--workers N` | `1` | Parallel download threads |
| `--output DIR` | `./output` | Root output directory |
| `--output-width N` | `640` | Final frame width |
| `--output-height N` | `480` | Final frame height |

### Output structure

```
output/
├── raw_videos/          # downloaded mp4s
├── frames/
│   ├── <video_hash>/    # one dir per source video
│   │   ├── 0000.000.jpg
│   │   ├── 0000.500.jpg
│   │   └── ...
└── metadata.csv         # source_url, video_file, timestamp_sec, frame_path
```

## Swapping the transform engine

The `apply_ego_morph` function in [processor.py](processor.py) is the single
injection point. To use a generative model instead:

```python
# Option A — monkey-patch
import processor

def my_diffusion_morph(image, pipeline=None):
    """Call Replicate / local Diffusers / Grok Vision API."""
    return call_my_model(image)

processor.apply_ego_morph = my_diffusion_morph
```

```python
# Option B — subclass EgoMorphPipeline
from processor import EgoMorphPipeline

class DiffusionPipeline(EgoMorphPipeline):
    def transform(self, image):
        return call_my_model(image)
```

## File map

| File | Role |
|------|------|
| `main.py` | CLI + orchestrator (download → extract → transform → CSV) |
| `processor.py` | Frame extraction, `EgoMorphPipeline`, `apply_ego_morph()` |
| `requirements.txt` | pip dependencies |

## License

MIT
