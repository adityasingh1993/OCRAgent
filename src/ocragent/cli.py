"""Command-line interface: `ocragent --help`."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from .config import load_settings

app = typer.Typer(add_completion=False, help="Handwritten screening-form extraction with local VLMs.")
template_app = typer.Typer(help="Template registry / onboarding.")
app.add_typer(template_app, name="template")
console = Console()


def _settings(config: Optional[Path], backend: Optional[str], mode: Optional[str], primary: Optional[str],
              whole_page_retry: bool = False):
    ov: dict = {}
    if backend:
        ov["backend"] = backend
    if mode:
        ov["mode"] = mode
    if primary:
        ov.setdefault("models", {})["primary"] = primary
    if whole_page_retry:
        ov["adjudicator"] = {"whole_page_retry": True}
    return load_settings(config, ov)


@app.command()
def extract(
    path: Path = typer.Argument(..., help="File or directory (pdf, tif, jpg, png, heic, ...)"),
    out: Path = typer.Option(Path("outputs"), help="Output directory for JSON results"),
    template: Optional[str] = typer.Option(None, help="Force a template id (skip identification)"),
    config: Optional[Path] = typer.Option(None, help="Settings YAML"),
    backend: Optional[str] = typer.Option(None, help="mlx | openai"),
    mode: Optional[str] = typer.Option(None, help="fast | accurate | max"),
    primary: Optional[str] = typer.Option(None, help="Override primary model id"),
    verbose: bool = typer.Option(False, "-v"),
    whole_page_retry: bool = typer.Option(False, "--whole-page-retry",
                                         help="Experimental single-field rereads using the whole page"),
    printed_label_retry: Optional[bool] = typer.Option(None, "--printed-label-retry/--no-printed-label-retry",
                                            help="Retry using printed labels and check blank fields for ink"),
):
    """Extract key-value JSON from forms."""
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    from .io import iter_inputs
    from .pipeline import Pipeline

    s = _settings(config, backend, mode, primary, whole_page_retry)
    if printed_label_retry is not None:
        s.adjudicator.printed_label_retry = printed_label_retry
    elif whole_page_retry:
        s.adjudicator.printed_label_retry = False
    pipe = Pipeline(s)
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for f in iter_inputs(path):
        console.print(f"[bold]{f.name}[/bold] ...")
        for r in pipe.process_file(f, template):
            name = f"{f.stem}.p{r.page}.json"
            (out / name).write_text(r.model_dump_json(indent=2), encoding="utf-8")
            n = len(r.fields)
            summary.append({"file": f.name, "page": r.page, "status": r.status,
                            "template": r.template.id if r.template else None,
                            "fields": n, "low_confidence": len(r.low_confidence_fields),
                            "seconds": r.meta.get("timings_s", {}).get("total")})
            console.print(f"  -> {r.status} template={summary[-1]['template']} fields={n} "
                          f"low_conf={len(r.low_confidence_fields)} t={summary[-1]['seconds']}s"
                          + (f" error={r.error}" if r.error else ""))
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


@app.command(name="eval")
def eval_cmd(
    pred: Path = typer.Option(Path("outputs"), help="Directory with extraction JSON"),
    gt: Path = typer.Option(..., help="Directory with ground-truth JSON files"),
    report: Optional[Path] = typer.Option(None, help="Where to write eval_report.md + errors.csv"),
    only_predicted: bool = typer.Option(False, help="Score only images present in --pred"),
    config: Optional[Path] = typer.Option(None),
):
    """Score extraction output against ground truth."""
    from .eval.harness import evaluate, write_report
    from .templates import TemplateRegistry

    s = load_settings(config)
    reg = TemplateRegistry(s.resolve(s.paths.templates), s.resolve("assets"))
    rep = evaluate(pred, gt, reg, only_predicted=only_predicted)
    write_report(rep, report or pred)
    console.print(rep.to_markdown())


@app.command(name="calibrate")
def calibrate_cmd(
    pred: Path = typer.Option(Path("outputs"), help="Directory with extraction JSON"),
    gt: Path = typer.Option(..., help="Directory with ground-truth JSON files"),
    target_precision: float = typer.Option(0.99, help="Target precision for status=verified"),
    write_yaml: Optional[Path] = typer.Option(None, help="Optional YAML path to write calibrated thresholds"),
    config: Optional[Path] = typer.Option(None),
):
    """Fit per-category confidence thresholds with Leave-One-Form-Out cross-validation."""
    from .eval.calibrate import calibrate, save_calibration_yaml
    from .templates import TemplateRegistry

    s = load_settings(config)
    reg = TemplateRegistry(s.resolve(s.paths.templates), s.resolve("assets"))
    res = calibrate(pred, gt, reg, target_precision=target_precision)
    md = res.to_markdown()
    (pred / "calibration_report.md").write_text(md, encoding="utf-8")
    console.print(md)
    if write_yaml:
        save_calibration_yaml(res, write_yaml)
        console.print(f"\nSaved calibrated thresholds to {write_yaml}")


@template_app.command("list")
def template_list(config: Optional[Path] = typer.Option(None)):
    """List registered templates."""
    from .templates import TemplateRegistry

    s = load_settings(config)
    reg = TemplateRegistry(s.resolve(s.paths.templates), s.resolve("assets"))
    tb = Table("id", "version", "name", "country", "fields", "ROIs", "reference")
    for t in reg.all():
        n_roi = sum(1 for f in t.fields if f.roi)
        tb.add_row(t.id, str(t.version), t.name, t.country, str(len(t.fields)), f"{n_roi}/{len(t.fields)}",
                   "yes" if reg.reference_path(t) else "no")
    console.print(tb)


@template_app.command("check")
def template_check(config: Optional[Path] = typer.Option(None)):
    """Validate all templates against the master schema."""
    import yaml

    from .templates import TemplateRegistry

    s = load_settings(config)
    reg = TemplateRegistry(s.resolve(s.paths.templates), s.resolve("assets"))
    master = yaml.safe_load(s.resolve(s.paths.master_schema).read_text(encoding="utf-8"))["keys"]
    bad = 0
    for t in reg.all():
        for f in t.fields:
            if f.key not in master:
                console.print(f"[yellow]{t.id}: key '{f.key}' not in master schema[/yellow]")
                bad += 1
            elif master[f.key].get("type") and master[f.key]["type"] != f.type.value:
                mtype = master[f.key]["type"]
                if {mtype, f.type.value} <= {"choice", "multi_choice"}:
                    continue
                console.print(f"[yellow]{t.id}: '{f.key}' type {f.type.value} != master {mtype}[/yellow]")
                bad += 1
    console.print(f"{len(reg)} templates, {bad} issue(s)")
    raise typer.Exit(1 if bad else 0)


@template_app.command("draft")
def template_draft(
    image: Path, id: str = typer.Option(...), name: str = typer.Option(...), country: str = typer.Option(...),
    locale: str = typer.Option(...), date_format: str = typer.Option("DD/MM/YY"),
    no_locate: bool = typer.Option(False, help="Skip ROI localisation"),
    config: Optional[Path] = typer.Option(None), backend: Optional[str] = typer.Option(None),
):
    """Onboarding agent: draft a new template YAML from a sample/blank form image."""
    from .agents.onboarding import draft_template
    from .llm import make_vlm

    s = _settings(config, backend, None, None)
    vlm = make_vlm(s.models.escalation or s.models.primary, s,
                   s.openai.escalation_url if s.models.escalation else s.openai.primary_url)
    out = draft_template(vlm, image, id, name, country, locale, date_format, s.resolve(s.paths.master_schema),
                         s.resolve("assets"), s.resolve(s.paths.templates), locate=not no_locate)
    console.print(f"Draft written to {out}. Review it, rename to {id}.yaml, then run `ocragent template check`.")


@template_app.command("add-rois")
def template_add_rois(
    template_file: Path, image: Path, config: Optional[Path] = typer.Option(None),
    backend: Optional[str] = typer.Option(None),
):
    """Onboarding agent: locate field ROIs of an existing template on a reference image."""
    from .agents.onboarding import add_rois
    from .llm import make_vlm

    s = _settings(config, backend, None, None)
    vlm = make_vlm(s.models.escalation or s.models.primary, s,
                   s.openai.escalation_url if s.models.escalation else s.openai.primary_url)
    out = add_rois(vlm, template_file, image, s.resolve("assets"))
    console.print(f"ROI proposal written to {out}. Review with `ocragent template preview`, then replace the original.")


@template_app.command("make-blank")
def template_make_blank(
    template_id: str = typer.Argument(..., help="Template id, e.g. us_ne_care"),
    images: list[Path] = typer.Argument(..., help="2 or more filled scans/PDFs of this form"),
    update_yaml: bool = typer.Option(True, help="Set reference_image in templates/<id>.yaml"),
    config: Optional[Path] = typer.Option(None),
):
    """Synthesize a clean reference image in git-ignored assets/ by aligning 2+ filled scans."""
    import yaml

    from .vision.blank import synthesize_blank

    s = load_settings(config)
    blank = synthesize_blank(images, s.registration.min_inliers, s.registration.min_inlier_ratio)
    assets = s.resolve("assets")
    assets.mkdir(parents=True, exist_ok=True)
    ref_name = f"{template_id}_v1_ref.png"
    out_path = assets / ref_name
    blank.save(out_path)
    console.print(f"Synthesized blank saved to {out_path} ({blank.width}x{blank.height})")
    if update_yaml:
        yml = s.resolve(s.paths.templates) / f"{template_id}.yaml"
        if yml.exists():
            txt = yml.read_text(encoding="utf-8")
            data = yaml.safe_load(txt)
            data["reference_image"] = ref_name
            # preserve YAML comments if simple single-line replacement works
            if "reference_image:" in txt:
                import re

                txt = re.sub(r"^reference_image:.*$", f"reference_image: {ref_name}", txt, count=1, flags=re.M)
                yml.write_text(txt, encoding="utf-8")
            else:
                yml.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
            console.print(f"Updated reference_image -> {ref_name} in {yml}")


@template_app.command("preview")
def template_preview(template_id: str, image: Optional[Path] = None, out: Path = Path("outputs/preview.png"),
                     config: Optional[Path] = typer.Option(None)):
    """Draw template ROIs on its reference image (or a registered input image) for review."""
    from PIL import Image, ImageDraw

    from .templates import TemplateRegistry
    from .vision.image_ops import normalize_page
    from .vision.register import register

    s = load_settings(config)
    reg = TemplateRegistry(s.resolve(s.paths.templates), s.resolve("assets"))
    t = reg.get(template_id)
    ref_p = reg.reference_path(t)
    if not ref_p:
        raise typer.BadParameter("template has no reference image in assets/")
    ref = Image.open(ref_p).convert("RGB")
    canvas = ref
    if image:
        r = register(normalize_page(Image.open(image).convert("RGB")), ref)
        console.print(f"registration ok={r.ok} rotation={r.rotation} inliers={r.inliers} ratio={r.inlier_ratio:.2f}")
        canvas = r.warped or ref
    canvas = canvas.copy()
    d = ImageDraw.Draw(canvas)
    W, H = canvas.size
    for f in t.fields:
        if f.roi:
            x0, y0, x1, y1 = f.roi
            d.rectangle([x0 * W, y0 * H, x1 * W, y1 * H], outline=(0, 160, 0), width=3)
            d.text((x0 * W + 3, y0 * H + 2), f.key, fill=(0, 120, 0))
        for o in f.options:
            if o.roi:
                x0, y0, x1, y1 = o.roi
                d.rectangle([x0 * W, y0 * H, x1 * W, y1 * H], outline=(0, 0, 220), width=2)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    console.print(f"Preview saved to {out}")


@app.command()
def doctor(config: Optional[Path] = typer.Option(None), backend: Optional[str] = typer.Option(None),
           primary: Optional[str] = typer.Option(None)):
    """Check environment, backend and a tiny model call."""
    import platform

    from PIL import Image

    from .llm import make_vlm
    from .templates import TemplateRegistry

    s = _settings(config, backend, None, primary)
    console.print(f"platform={platform.platform()} python={platform.python_version()} backend={s.backend}")
    reg = TemplateRegistry(s.resolve(s.paths.templates), s.resolve("assets"))
    console.print(f"templates loaded: {len(reg)}")
    vlm = make_vlm(s.models.primary, s, s.openai.primary_url)
    img = Image.new("RGB", (200, 60), "white")
    try:
        txt = vlm.generate("Reply with the single word OK.", [img], max_tokens=256)
        if not txt.strip():
            raise RuntimeError("model returned empty text (check thinking budget or model tag)")
        console.print(f"[green]primary model {s.models.primary} responded: {txt!r}[/green]")
    except Exception as e:
        console.print(f"[red]primary model call failed: {e}[/red]")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
