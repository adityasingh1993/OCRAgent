"""Image normalisation, colour dropout, ink detection, crops (OpenCV, deterministic)."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from ..templates.model import DropoutColor


def pil_to_bgr(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def bgr_to_pil(arr: np.ndarray) -> Image.Image:
    if arr.ndim == 2:
        return Image.fromarray(arr)
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


def normalize_page(img: Image.Image, min_long_side: int = 1600, max_long_side: int = 4000) -> Image.Image:
    """Upscale small (WhatsApp) images, cap very large scans."""
    w, h = img.size
    long_side = max(w, h)
    if long_side < min_long_side:
        s = min_long_side / long_side
        img = img.resize((round(w * s), round(h * s)), Image.LANCZOS)
    elif long_side > max_long_side:
        s = max_long_side / long_side
        img = img.resize((round(w * s), round(h * s)), Image.LANCZOS)
    return img


def resize_max(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    s = max_side / max(w, h)
    return img.resize((round(w * s), round(h * s)), Image.LANCZOS)


def rotate_k90(img: Image.Image, deg: int) -> Image.Image:
    """Rotate counter-clockwise by deg in {0, 90, 180, 270}."""
    deg %= 360
    if deg == 0:
        return img
    return img.rotate(deg, expand=True)


def dropout_mask(bgr: np.ndarray, colors: list[DropoutColor]) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for c in colors:
        h0, h1 = c.h
        lo_s, lo_v = c.s_min, c.v_min
        if h0 <= h1:
            m = cv2.inRange(hsv, (h0, lo_s, lo_v), (h1, 255, 255))
        else:  # wraps around red
            m = cv2.inRange(hsv, (h0, lo_s, lo_v), (179, 255, 255)) | cv2.inRange(hsv, (0, lo_s, lo_v), (h1, 255, 255))
        mask |= m
    return mask


def apply_dropout(img: Image.Image, colors: list[DropoutColor]) -> Image.Image:
    if not colors:
        return img
    bgr = pil_to_bgr(img)
    m = dropout_mask(bgr, colors)
    bgr[m > 0] = (255, 255, 255)
    return bgr_to_pil(bgr)


def binarize(img: Image.Image) -> Image.Image:
    g = cv2.cvtColor(pil_to_bgr(img), cv2.COLOR_BGR2GRAY)
    b = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15)
    return Image.fromarray(b).convert("RGB")


def enhance_contrast(img: Image.Image) -> Image.Image:
    lab = cv2.cvtColor(pil_to_bgr(img), cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(l)
    return bgr_to_pil(cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR))


def ink_ratio(img: Image.Image, border: float = 0.08) -> float:
    """Fraction of dark (ink) pixels in the inner area of a crop (after dropout)."""
    g = cv2.cvtColor(pil_to_bgr(img), cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    by, bx = int(h * border), int(w * border)
    inner = g[by:h - by or h, bx:w - bx or w]
    if inner.size == 0:
        return 0.0
    _, th = cv2.threshold(inner, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Otsu on a blank crop finds noise; require real darkness too
    dark = (inner < 140) & (th > 0)
    return float(dark.mean())


def crop_norm(img: Image.Image, box: list[float], pad: float = 0.0) -> Image.Image:
    """Crop with a normalised [x0,y0,x1,y1] box and relative padding."""
    w, h = img.size
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    x0, x1 = x0 - bw * pad, x1 + bw * pad
    y0, y1 = y0 - bh * pad, y1 + bh * pad
    px = (max(0, int(x0 * w)), max(0, int(y0 * h)), min(w, int(np.ceil(x1 * w))), min(h, int(np.ceil(y1 * h))))
    if px[2] - px[0] < 2 or px[3] - px[1] < 2:
        raise ValueError(f"degenerate crop {box}")
    return img.crop(px)


def upscale_crop(img: Image.Image, min_h: int = 112, max_side: int = 896, grid: int = 28) -> Image.Image:
    """Scale a field crop to a readable size and pad to Qwen-VL 28px grid multiples.

    Quantizing dimensions to `grid` (28px) prevents Metal (MLX) and llama.cpp vision
    runners from allocating a new compute graph / buffer cache entry for every crop size,
    and guarantees `min(w, h) >= 2 * grid` so ViT processors never reject thin crops.
    """
    w, h = img.size
    s = 1.0
    if h < min_h:
        s = min_h / max(1, h)
    if max(w, h) * s > max_side:
        s = max_side / max(1, max(w, h))
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    if (nw, nh) != (w, h):
        img = img.resize((nw, nh), Image.LANCZOS)
    min_dim = 2 * grid
    pw = max(min_dim, ((nw + grid - 1) // grid) * grid)
    ph = max(min_dim, ((nh + grid - 1) // grid) * grid)
    if (pw, ph) == (nw, nh):
        return img
    canvas = Image.new("RGB", (pw, ph), (255, 255, 255))
    canvas.paste(img.convert("RGB"), ((pw - nw) // 2, (ph - nh) // 2))
    return canvas
