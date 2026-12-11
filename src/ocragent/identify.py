"""Template identification: registration against reference images, else VLM + anchor text."""
from __future__ import annotations

import logging
from dataclasses import dataclass

from PIL import Image
from rapidfuzz import fuzz

from .config import Settings
from .llm import VLM
from .readers import prompts
from .templates import Template, TemplateRegistry
from .vision.image_ops import resize_max
from .vision.register import Registration, register

log = logging.getLogger(__name__)


@dataclass
class Identification:
    template: Template | None
    method: str                       # registration | vlm | forced | none
    score: float
    rotation_ccw: int = 0             # rotation to apply to the page (if not registered)
    registration: Registration | None = None
    title_text: str | None = None


def identify(page: Image.Image, registry: TemplateRegistry, vlm: VLM, s: Settings,
             forced_id: str | None = None) -> Identification:
    templates = registry.all()
    if forced_id:
        t = registry.get(forced_id)
        reg = _try_register(page, t, registry, s)
        if reg and reg.ok:
            return Identification(t, "forced", 1.0, reg.rotation, reg)
        rot = _vlm_rotation(page, [t], vlm)
        return Identification(t, "forced", 1.0, rot)

    # 1) registration against reference images (deterministic, most reliable)
    best: tuple[Template, Registration] | None = None
    page_features = {}
    for t in templates:
        reg = _try_register(page, t, registry, s, page_features)
        if reg and reg.ok and (best is None or reg.inliers > best[1].inliers):
            best = (t, reg)
    if best:
        t, reg = best
        return Identification(t, "registration", min(1.0, reg.inlier_ratio * 2), reg.rotation, reg)

    # 2) VLM classification cross-checked with printed anchor text
    try:
        d = vlm.generate_json(prompts.identify_prompt(templates), [resize_max(page, 1280)], prompts.SYSTEM,
                              max_tokens=1024)
    except Exception as e:
        log.warning("identify failed: %s", e)
        return Identification(None, "none", 0.0)
    tid = str(d.get("template_id", "unknown"))
    title = str(d.get("title_text") or "")
    rot_cw = int(d.get("rotation", 0) or 0) % 360
    rot_ccw = (360 - rot_cw) % 360 if rot_cw in (90, 180, 270) else 0

    def anchor_score(t: Template) -> float:
        if not t.identify.anchors or not title:
            return 0.0
        return max(fuzz.partial_ratio(a.lower(), title.lower()) for a in t.identify.anchors) / 100

    scored = sorted(((anchor_score(t), t) for t in templates), key=lambda x: x[0], reverse=True)
    by_id = {t.id: t for t in templates}
    if tid in by_id:
        a = anchor_score(by_id[tid])
        return Identification(by_id[tid], "vlm", 0.6 + 0.4 * a, rot_ccw, title_text=title)
    if scored and scored[0][0] >= 0.85:
        return Identification(scored[0][1], "vlm", scored[0][0] * 0.8, rot_ccw, title_text=title)
    return Identification(None, "none", 0.0, rot_ccw, title_text=title)


def _try_register(page: Image.Image, t: Template, registry: TemplateRegistry, s: Settings,
                  page_features=None) -> Registration | None:
    ref_path = registry.reference_path(t)
    if not ref_path:
        return None
    try:
        ref = Image.open(ref_path).convert("RGB")
        return register(page, ref, s.registration.min_inliers, s.registration.min_inlier_ratio,
                        page_features=page_features)
    except Exception as e:
        log.warning("registration with %s failed: %s", t.id, e)
        return None


def _vlm_rotation(page: Image.Image, templates: list[Template], vlm: VLM) -> int:
    try:
        d = vlm.generate_json(prompts.identify_prompt(templates), [resize_max(page, 1024)], prompts.SYSTEM,
                              max_tokens=512)
        rot_cw = int(d.get("rotation", 0) or 0) % 360
        return (360 - rot_cw) % 360 if rot_cw in (90, 180, 270) else 0
    except Exception:
        return 0
