"""Register a page to a template reference image (rotation + perspective).

Tries 0/90/180/270 (and optionally mirrored) and keeps the hypothesis with the most
RANSAC inliers. Robust to intentionally vertical text on forms, unlike text-direction
classifiers.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .image_ops import pil_to_bgr, rotate_k90

_WORK_SIDE = 1400  # feature matching resolution


@dataclass
class Registration:
    ok: bool
    rotation: int                 # degrees CCW applied to the input before warping
    inliers: int
    inlier_ratio: float
    warped: Image.Image | None    # input warped into the reference frame (reference size)
    homography: np.ndarray | None


def _gray_small(img: Image.Image) -> tuple[np.ndarray, float]:
    g = cv2.cvtColor(pil_to_bgr(img), cv2.COLOR_BGR2GRAY)
    s = _WORK_SIDE / max(g.shape)
    if s < 1:
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    else:
        s = 1.0
    return g, s


def _detector():
    try:
        return cv2.SIFT_create(nfeatures=4000), cv2.NORM_L2
    except Exception:  # pragma: no cover
        return cv2.ORB_create(nfeatures=5000), cv2.NORM_HAMMING


def _features(img, det):
    g, s = _gray_small(img)
    kp, des = det.detectAndCompute(g, None)
    return kp, des, s


def _match(ref_kp, ref_des, features, norm):
    kp, des, s = features
    if des is None or ref_des is None or len(kp) < 8:
        return None, 0, 0.0
    matcher = cv2.BFMatcher(norm)
    raw = matcher.knnMatch(des, ref_des, k=2)
    good = [m for m, *rest in raw if rest and m.distance < 0.75 * rest[0].distance]
    if len(good) < 8:
        return None, len(good), 0.0
    src = np.float32([kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2) / s
    dst = np.float32([ref_kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 6.0)
    if H is None:
        return None, 0, 0.0
    inl = int(mask.sum())
    return H, inl, inl / max(1, len(good))


def register(img: Image.Image, reference: Image.Image, min_inliers: int = 40, min_ratio: float = 0.25,
             try_mirror: bool = False, *, page_features=None) -> Registration:
    det, norm = _detector()
    ref_g, ref_s = _gray_small(reference)
    ref_kp, ref_des = det.detectAndCompute(ref_g, None)
    best = Registration(False, 0, 0, 0.0, None, None)
    best_H = None
    candidates = [(r, False) for r in (0, 90, 180, 270)]
    if try_mirror:
        candidates += [(r, True) for r in (0, 90, 180, 270)]
    for rot, mirror in candidates:
        key = (rot, mirror)
        cand_size = img.size[::-1] if rot in (90, 270) else img.size
        if page_features is not None and key in page_features:
            features = page_features[key]
        else:
            cand = rotate_k90(img, rot)
            if mirror:
                cand = cand.transpose(Image.FLIP_LEFT_RIGHT)
            features = _features(cand, det)
            if page_features is not None:
                page_features[key] = features
        H, inl, ratio = _match(ref_kp, ref_des, features, norm)
        if H is None:
            continue
        S_chk = np.diag([1 / ref_s, 1 / ref_s, 1.0])
        if not _sane(S_chk @ H, cand_size, reference.size):
            continue
        if inl > best.inliers:
            best = Registration(False, rot, inl, ratio, None, None)
            best_H = (H, rot, mirror)
    if best_H is None:
        return best
    H, rot, mirror = best_H
    cand = rotate_k90(img, rot)
    if mirror:
        cand = cand.transpose(Image.FLIP_LEFT_RIGHT)
    # H maps candidate(full-res) -> reference(small); scale to reference full-res
    S = np.diag([1 / ref_s, 1 / ref_s, 1.0])
    H_full = S @ H
    w, h = reference.size
    warped = cv2.warpPerspective(pil_to_bgr(cand), H_full, (w, h), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    ok = best.inliers >= min_inliers and best.inlier_ratio >= min_ratio and _sane(H_full, cand.size, (w, h))
    return Registration(ok, best.rotation, best.inliers, best.inlier_ratio,
                        Image.fromarray(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)), H_full)


def _sane(H: np.ndarray, src_size, dst_size) -> bool:
    """Reject degenerate homographies (flips, >35 deg residual rotation, extreme scaling)."""
    w, h = src_size
    pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    out = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
    area = cv2.contourArea(out.astype(np.float32))
    ref_area = dst_size[0] * dst_size[1]
    if not (cv2.isContourConvex(out.astype(np.float32)) and 0.2 * ref_area < area < 5 * ref_area):
        return False
    # Candidate is already pre-rotated by 0/90/180/270; H should only fix skew/perspective (<35 deg)
    top_vec = out[1] - out[0]
    left_vec = out[3] - out[0]
    top_ang = abs(np.degrees(np.arctan2(top_vec[1], top_vec[0])))
    left_ang = abs(np.degrees(np.arctan2(left_vec[0], left_vec[1])))
    # Positive orientation (not mirrored): cross(top, left) > 0
    cross = top_vec[0] * left_vec[1] - top_vec[1] * left_vec[0]
    return top_ang <= 35.0 and left_ang <= 35.0 and cross > 0
