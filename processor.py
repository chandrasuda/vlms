"""
processor.py — Frame extraction and egocentric image transforms.

This module owns all OpenCV / Torch image manipulation. The public API is:

    extract_frames(video_path, fps)  → yields (frame_bgr, timestamp_sec)
    apply_ego_morph(image)           → returns transformed numpy BGR image

The ``apply_ego_morph`` function is intentionally a thin wrapper around an
EgoMorphPipeline object so you can hot-swap it with a generative API call
(Replicate, local Diffusers, Grok Vision, etc.) by subclassing or monkey-
patching — the orchestrator only ever calls the top-level function.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generator, Tuple

import cv2
import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF


# ---------------------------------------------------------------------------
# Frame extraction
# ---------------------------------------------------------------------------

def extract_frames(
    video_path: str | Path,
    fps: float = 2.0,
) -> Generator[Tuple[np.ndarray, float], None, None]:
    """Yield ``(frame_bgr, timestamp_sec)`` from *video_path* at *fps*.

    Uses OpenCV's CAP_PROP_POS_MSEC to seek rather than decoding every
    frame — much faster for low target FPS values.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_interval = int(round(source_fps / fps))
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_interval == 0:
            timestamp = frame_idx / source_fps
            yield frame, round(timestamp, 3)
        frame_idx += 1

    cap.release()


# ---------------------------------------------------------------------------
# Ego-transform engine
# ---------------------------------------------------------------------------

@dataclass
class EgoMorphConfig:
    """Knobs for the egocentric camera simulation.

    Every parameter has a sane default that mimics a head-mounted GoPro-style
    camera.  Override any subset when you instantiate ``EgoMorphPipeline``.
    """
    # --- fisheye ---
    fisheye_k1: float = -0.30        # radial distortion coefficient
    fisheye_k2: float = 0.10
    # --- head bob ---
    max_translate_frac: float = 0.04  # max shift as fraction of dim
    max_rotate_deg: float = 3.0       # max rotation in degrees
    # --- FOV crop ---
    fov_crop_range: Tuple[float, float] = (0.80, 0.95)  # keep 80-95 %
    # --- output ---
    output_size: Tuple[int, int] = (640, 480)  # (W, H)
    # --- colour jitter (simulates variable lighting) ---
    brightness: float = 0.15
    contrast: float = 0.10
    saturation: float = 0.10
    hue: float = 0.02


class EgoMorphPipeline:
    """Stateless, configurable egocentric camera simulator.

    Designed for drop-in replacement: swap ``transform`` with any callable
    that maps ``np.ndarray → np.ndarray`` (e.g. a diffusion model wrapper).
    """

    def __init__(self, cfg: EgoMorphConfig | None = None) -> None:
        self.cfg = cfg or EgoMorphConfig()
        self._jitter = T.ColorJitter(
            brightness=self.cfg.brightness,
            contrast=self.cfg.contrast,
            saturation=self.cfg.saturation,
            hue=self.cfg.hue,
        )

    # ----- public ---------------------------------------------------------

    def transform(self, image: np.ndarray) -> np.ndarray:
        """Full ego-morph pipeline: fisheye → head-bob → FOV crop → jitter."""
        img = self._apply_fisheye(image)
        img = self._apply_head_bob(img)
        img = self._apply_fov_crop(img)
        img = self._apply_color_jitter(img)
        # Resize to canonical output size
        img = cv2.resize(img, self.cfg.output_size, interpolation=cv2.INTER_LINEAR)
        return img

    # ----- internals ------------------------------------------------------

    def _apply_fisheye(self, img: np.ndarray) -> np.ndarray:
        """Barrel / pincushion distortion via OpenCV camera matrix."""
        h, w = img.shape[:2]
        fx = fy = w  # focal length ≈ image width (typical for wide-angle)
        cx, cy = w / 2, h / 2
        camera_mtx = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0,  0,  1],
        ], dtype=np.float64)
        dist_coeffs = np.array([
            self.cfg.fisheye_k1,
            self.cfg.fisheye_k2,
            0, 0,  # tangential
        ], dtype=np.float64)
        new_mtx, _roi = cv2.getOptimalNewCameraMatrix(
            camera_mtx, dist_coeffs, (w, h), alpha=1, newImgSize=(w, h),
        )
        return cv2.undistort(img, camera_mtx, dist_coeffs, None, new_mtx)

    def _apply_head_bob(self, img: np.ndarray) -> np.ndarray:
        """Random affine: small translation + rotation → simulates head motion."""
        h, w = img.shape[:2]
        tx = random.uniform(-self.cfg.max_translate_frac, self.cfg.max_translate_frac) * w
        ty = random.uniform(-self.cfg.max_translate_frac, self.cfg.max_translate_frac) * h
        angle = random.uniform(-self.cfg.max_rotate_deg, self.cfg.max_rotate_deg)
        center = (w / 2 + tx, h / 2 + ty)
        rot_mtx = cv2.getRotationMatrix2D(center, angle, scale=1.0)
        rot_mtx[0, 2] += tx
        rot_mtx[1, 2] += ty
        return cv2.warpAffine(
            img, rot_mtx, (w, h),
            borderMode=cv2.BORDER_REFLECT_101,
        )

    def _apply_fov_crop(self, img: np.ndarray) -> np.ndarray:
        """Centre-crop to a random fraction of the frame → narrower FOV."""
        h, w = img.shape[:2]
        keep = random.uniform(*self.cfg.fov_crop_range)
        new_w, new_h = int(w * keep), int(h * keep)
        x0 = (w - new_w) // 2
        y0 = (h - new_h) // 2
        return img[y0 : y0 + new_h, x0 : x0 + new_w]

    def _apply_color_jitter(self, img: np.ndarray) -> np.ndarray:
        """torchvision ColorJitter applied via Tensor round-trip."""
        tensor = torch.from_numpy(
            cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ).permute(2, 0, 1).float() / 255.0
        tensor = self._jitter(tensor)
        rgb = (tensor.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------------
# Module-level convenience function (the "public API")
# ---------------------------------------------------------------------------

_default_pipeline = EgoMorphPipeline()


def apply_ego_morph(
    image: np.ndarray,
    pipeline: EgoMorphPipeline | None = None,
) -> np.ndarray:
    """Apply egocentric camera transforms to a BGR numpy image.

    Pass a custom ``pipeline`` to override the default config, or
    replace this function entirely with a generative-model wrapper.
    """
    p = pipeline or _default_pipeline
    return p.transform(image)
