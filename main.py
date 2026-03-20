#!/usr/bin/env python3
"""
main.py — Orchestrator for synthetic egocentric dataset generation.

Usage:
    python main.py                        # process default demo URLs
    python main.py --urls urls.txt        # one URL per line
    python main.py --fps 4 --workers 2    # override FPS & parallelism

The pipeline:
    1. Download short video segments via yt-dlp.
    2. Extract frames at configurable FPS.
    3. Apply ego-morph transforms (fisheye, head-bob, FOV, jitter).
    4. Save processed frames + metadata CSV.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List

import cv2

from processor import EgoMorphConfig, EgoMorphPipeline, apply_ego_morph, extract_frames

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("ego-gen")

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_URLS: List[str] = [
    # Replace with real public POV video URLs.
    # These are placeholders — the download step will skip any that fail.
    "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
]

OUTPUT_DIR = Path("output")
RAW_DIR = OUTPUT_DIR / "raw_videos"
FRAMES_DIR = OUTPUT_DIR / "frames"
META_CSV = OUTPUT_DIR / "metadata.csv"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _url_hash(url: str) -> str:
    """Deterministic short hash so filenames are filesystem-safe."""
    return hashlib.sha256(url.encode()).hexdigest()[:12]


def download_video(
    url: str,
    dest_dir: Path,
    max_duration: int = 120,
) -> Path | None:
    """Download *url* into *dest_dir* using yt-dlp.

    Returns the local path on success, ``None`` on failure.
    ``max_duration`` caps the download length in seconds.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    slug = _url_hash(url)
    out_template = str(dest_dir / f"{slug}.%(ext)s")

    cmd = [
        sys.executable, "-m", "yt_dlp",
        "--no-playlist",
        "--format", "worst[ext=mp4]/worst",  # small & fast
        "--output", out_template,
        "--match-filter", f"duration<={max_duration}",
        "--no-overwrites",
        "--quiet",
        url,
    ]

    log.info("⬇  downloading %s …", url[:80])
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=300)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        log.warning("⚠  download failed for %s: %s", url[:60], exc)
        return None

    # yt-dlp may choose an extension; glob for the slug prefix.
    hits = sorted(dest_dir.glob(f"{slug}.*"))
    return hits[0] if hits else None


def process_video(
    url: str,
    video_path: Path,
    fps: float,
    pipeline: EgoMorphPipeline,
) -> List[dict]:
    """Extract → transform → save frames.  Returns metadata rows."""
    video_frames_dir = FRAMES_DIR / video_path.stem
    video_frames_dir.mkdir(parents=True, exist_ok=True)

    rows: List[dict] = []
    for frame_bgr, ts in extract_frames(video_path, fps=fps):
        morphed = apply_ego_morph(frame_bgr, pipeline=pipeline)

        fname = f"{ts:08.3f}.jpg"
        out_path = video_frames_dir / fname
        cv2.imwrite(str(out_path), morphed, [cv2.IMWRITE_JPEG_QUALITY, 92])

        rows.append({
            "source_url": url,
            "video_file": str(video_path),
            "timestamp_sec": ts,
            "frame_path": str(out_path),
        })

    log.info("✓  %s → %d frames", video_path.name, len(rows))
    return rows


# ---------------------------------------------------------------------------
# CSV writer
# ---------------------------------------------------------------------------

def write_metadata(rows: List[dict], path: Path) -> None:
    """Append (or create) the metadata CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists()
    fieldnames = ["source_url", "video_file", "timestamp_sec", "frame_path"]

    with open(path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)

    log.info("📄  metadata → %s  (%d rows total)", path, len(rows))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate synthetic egocentric frames from public videos.",
    )
    p.add_argument(
        "--urls", type=Path, default=None,
        help="Text file with one video URL per line.",
    )
    p.add_argument(
        "--fps", type=float, default=2.0,
        help="Target extraction FPS (default: 2).",
    )
    p.add_argument(
        "--max-duration", type=int, default=120,
        help="Max video duration in seconds to download (default: 120).",
    )
    p.add_argument(
        "--workers", type=int, default=1,
        help="Parallel download workers (default: 1).",
    )
    p.add_argument(
        "--output", type=Path, default=OUTPUT_DIR,
        help="Root output directory (default: ./output).",
    )
    p.add_argument(
        "--output-width", type=int, default=640,
        help="Frame output width (default: 640).",
    )
    p.add_argument(
        "--output-height", type=int, default=480,
        help="Frame output height (default: 480).",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    # Resolve output dirs from CLI
    global OUTPUT_DIR, RAW_DIR, FRAMES_DIR, META_CSV
    OUTPUT_DIR = args.output
    RAW_DIR = OUTPUT_DIR / "raw_videos"
    FRAMES_DIR = OUTPUT_DIR / "frames"
    META_CSV = OUTPUT_DIR / "metadata.csv"

    # Load URLs
    if args.urls and args.urls.exists():
        urls = [
            line.strip()
            for line in args.urls.read_text().splitlines()
            if line.strip() and not line.startswith("#")
        ]
    else:
        urls = DEFAULT_URLS
        if args.urls:
            log.warning("URL file %s not found — using defaults.", args.urls)

    log.info("🎬  %d video(s) queued", len(urls))

    # Build pipeline with CLI-specified output size
    cfg = EgoMorphConfig(output_size=(args.output_width, args.output_height))
    pipeline = EgoMorphPipeline(cfg)

    # Step 1 — download
    video_map: dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(download_video, url, RAW_DIR, args.max_duration): url
            for url in urls
        }
        for fut in as_completed(futures):
            url = futures[fut]
            path = fut.result()
            if path:
                video_map[url] = path

    if not video_map:
        log.error("No videos downloaded — nothing to process.")
        sys.exit(1)

    # Step 2 — extract + transform + save
    all_rows: List[dict] = []
    t0 = time.perf_counter()
    for url, vpath in video_map.items():
        rows = process_video(url, vpath, args.fps, pipeline)
        all_rows.extend(rows)

    elapsed = time.perf_counter() - t0
    log.info("⏱  processed %d frames in %.1f s", len(all_rows), elapsed)

    # Step 3 — write CSV
    write_metadata(all_rows, META_CSV)

    log.info("🏁  done — output in %s", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
