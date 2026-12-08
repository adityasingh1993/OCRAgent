"""Synthesize a clean reference blank from 2+ filled scans of the same form.

Paper is bright and pen ink is dark: after aligning all scans to the first scan via SIFT
homography, taking a small local-dilation-guarded lightness maximum removes handwriting
wherever two writers did not ink the exact same pixel, while preserving printed borders,
boxes, and captions that appear on every copy.

Synthesized reference images should still be stored in git-ignored `assets/` in case two
samples happened to share ink at the same spot.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..io import load_document
from .image_ops import bgr_to_pil, normalize_page, pil_to_bgr
from .register import register


def synthesize_blank(paths: list[str | Path], min_inliers: int = 40, min_ratio: float = 0.25) -> Image.Image:
    if len(paths) < 2:
        raise ValueError("synthesize_blank requires at least 2 sample scans of the same template")

    imgs: list[Image.Image] = []
    for p in paths:
        pages = load_document(p)
        if not pages:
            raise ValueError(f"no pages loaded from {p}")
        imgs.append(normalize_page(pages[0].image))

    base = imgs[0]
    aligned_bgr = [pil_to_bgr(base)]
    for p, im in zip(paths[1:], imgs[1:]):
        reg = register(im, base, min_inliers=min_inliers, min_ratio=min_ratio)
        if not reg.ok or reg.warped is None:
            raise RuntimeError(
                f"could not align {p} to {paths[0]} (inliers={reg.inliers}, ratio={reg.inlier_ratio:.2f})"
            )
        aligned_bgr.append(pil_to_bgr(reg.warped))

    # Align sub-pixel jitter on printed lines: for each auxiliary image, allow a 3x3
    # minimum (darkest neighbour) when checking whether dark ink is printed on ALL forms,
    # while taking the brightest pixel wherever ink appears on only a subset of forms.
    stack = np.stack(aligned_bgr, axis=0)  # (N, H, W, 3) uint8
    gray = np.stack([cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) for a in aligned_bgr], axis=0)  # (N, H, W)

    # Pixel with maximum luminance across the N aligned scans removes non-overlapping ink
    brightest_idx = np.argmax(gray, axis=0)  # (H, W)
    h, w = gray.shape[1:]
    yy, xx = np.ogrid[:h, :w]
    clean = stack[brightest_idx, yy, xx]

    # Printed lines with 1px registration jitter could look slightly faint after max();
    # restore printed ink where EVERY scan has a dark pixel within a 3x3 neighbourhood.
    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    local_min = np.stack([cv2.erode(a, k3) for a in aligned_bgr], axis=0)  # darkest in 3x3 per scan
    consensus_printed = np.max(local_min, axis=0)  # dark only if ALL scans are dark within 3x3
    printed_mask = cv2.cvtColor(consensus_printed, cv2.COLOR_BGR2GRAY) < 175
    out = clean.copy()
    out[printed_mask] = np.minimum(out[printed_mask], stack[0][printed_mask])
    return bgr_to_pil(out)
