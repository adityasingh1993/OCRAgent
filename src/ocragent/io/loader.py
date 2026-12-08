"""Load any document format into a list of RGB page images.

Supported: PDF (scanned or digital; AcroForm values are captured), TIFF (multi-page,
1-bit fax), HEIC/HEIF, JPEG, PNG, WebP, BMP, GIF. EXIF orientation is applied.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageOps, ImageSequence

try:  # optional HEIC support
    import pillow_heif  # type: ignore

    pillow_heif.register_heif_opener()
    _HEIF = True
except Exception:  # pragma: no cover
    _HEIF = False

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".heic", ".heif", ".jfif"}
PDF_EXT = {".pdf"}
SUPPORTED_EXT = IMAGE_EXT | PDF_EXT


@dataclass
class PageImage:
    image: Image.Image            # RGB
    source: str
    page_no: int = 1              # 1-based
    dpi: float | None = None
    bilevel: bool = False         # originally 1-bit (fax TIFF) -> no colour dropout possible
    pdf_form_fields: dict[str, str] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return f"{Path(self.source).name}#p{self.page_no}"


def _to_rgb(img: Image.Image) -> tuple[Image.Image, bool]:
    bilevel = img.mode == "1"
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        bg = Image.new("RGB", img.size, (255, 255, 255))
        rgba = img.convert("RGBA")
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg, bilevel
    return img.convert("RGB"), bilevel


def _load_image_file(path: Path) -> list[PageImage]:
    if path.suffix.lower() in {".heic", ".heif"} and not _HEIF:
        raise RuntimeError("HEIC support requires `pip install pillow-heif`")
    pages: list[PageImage] = []
    with Image.open(path) as im:
        dpi = im.info.get("dpi", (None,))[0] if isinstance(im.info.get("dpi"), tuple) else None
        for i, frame in enumerate(ImageSequence.Iterator(im), start=1):
            rgb, bilevel = _to_rgb(frame.copy())
            pages.append(PageImage(rgb, str(path), i, float(dpi) if dpi else None, bilevel))
    return pages


def _load_pdf(path: Path, dpi: int = 300) -> list[PageImage]:
    import pypdfium2 as pdfium  # lazy

    pdf = pdfium.PdfDocument(str(path))
    form_values: dict[str, str] = {}
    try:  # digital/fillable PDFs: grab AcroForm values when available
        from pypdf import PdfReader  # optional dependency

        fields = PdfReader(str(path)).get_fields() or {}
        form_values = {k: str(v.get("/V")) for k, v in fields.items() if v.get("/V") not in (None, "")}
    except Exception:
        pass
    pages = []
    for i in range(len(pdf)):
        page = pdf[i]
        pil = page.render(scale=dpi / 72).to_pil()
        rgb, _ = _to_rgb(pil)
        pages.append(PageImage(rgb, str(path), i + 1, float(dpi), False, form_values if i == 0 else {}))
    return pages


def load_document(path: str | Path, pdf_dpi: int = 300) -> list[PageImage]:
    path = Path(path)
    ext = path.suffix.lower()
    if ext in PDF_EXT:
        return _load_pdf(path, pdf_dpi)
    if ext in IMAGE_EXT:
        return _load_image_file(path)
    # unknown extension: let Pillow sniff the content
    try:
        return _load_image_file(path)
    except Exception as e:
        raise ValueError(f"Unsupported file format: {path}") from e


def iter_inputs(path: str | Path) -> Iterable[Path]:
    p = Path(path)
    if p.is_dir():
        for f in sorted(p.rglob("*")):
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXT:
                yield f
    else:
        yield p
