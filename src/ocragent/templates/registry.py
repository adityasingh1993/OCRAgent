"""Template registry: loads all templates/*.yaml, hot-reloadable."""
from __future__ import annotations

import logging
from pathlib import Path

import yaml

from .model import Template

log = logging.getLogger(__name__)


class TemplateRegistry:
    def __init__(self, templates_dir: str | Path, assets_dir: str | Path | None = None):
        self.dir = Path(templates_dir)
        self.assets_dir = Path(assets_dir) if assets_dir else self.dir.parent / "assets"
        self._templates: dict[str, Template] = {}
        self._mtimes: dict[Path, float] = {}
        self.reload()

    def reload(self) -> None:
        templates: dict[str, Template] = {}
        mtimes = {}
        for f in self._files():
            try:
                t = Template.model_validate(yaml.safe_load(f.read_text(encoding="utf-8")))
            except Exception as e:  # keep serving other templates
                log.error("Invalid template %s: %s", f, e)
                continue
            prev = templates.get(t.id)
            if prev is None or t.version > prev.version:
                templates[t.id] = t
            mtimes[f] = f.stat().st_mtime
        self._templates, self._mtimes = templates, mtimes

    def maybe_reload(self) -> None:
        current = {f: f.stat().st_mtime for f in self._files()}
        if current != self._mtimes:
            self.reload()

    def _files(self) -> list[Path]:
        # drafts (*.draft.yaml) and ROI proposals (*.rois.yaml) are not live until reviewed
        return [f for f in sorted(self.dir.glob("*.y*ml")) if ".draft." not in f.name and ".rois." not in f.name]

    def all(self) -> list[Template]:
        return list(self._templates.values())

    def get(self, template_id: str) -> Template:
        tid = template_id.split("@")[0]
        return self._templates[tid]

    def reference_path(self, t: Template) -> Path | None:
        if not t.reference_image:
            return None
        p = Path(t.reference_image)
        p = p if p.is_absolute() else self.assets_dir / p
        return p if p.exists() else None

    def __len__(self) -> int:
        return len(self._templates)
