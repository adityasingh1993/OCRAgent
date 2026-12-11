"""Local page reviews for the unknown-form reader."""
from html import escape
import json
from pathlib import Path
from tempfile import mkdtemp


class PageLog:
    def __init__(self, root, source, number, image):
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        self.path = Path(mkdtemp(prefix=f"{Path(source).stem[:64]}-p{number:03d}-", dir=root))
        self.calls = []
        image.save(self.path / "page.png")

    def finish(self, result):
        return self.write_review(self.path, result, self.calls)

    @staticmethod
    def write_review(path, result, calls):
        annotations = [f.model_dump(mode="json") for f in result.fields.values()]
        manifest = dict(file=result.file, page=result.page, status=result.status, image="page.png",
                        annotations=annotations, data=result.data, native_data=result.native_data,
                        english_data=result.english_data, translation=result.meta.get("english_translation"),
                        calls=calls)
        (path / "annotations.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                                     encoding="utf-8")
        rows = []
        for field in annotations:
            value = field["value"]
            if not isinstance(value, str):
                value = json.dumps(value, ensure_ascii=False)
            cells = [field["key"], field["label"], value]
            if result.english_data is not None:
                english = result.english_data.get(field["key"], {})
                cells.extend(str(english[k]) if english.get(k) is not None else "—" for k in ("label", "value"))
            rows.append("<tr>" + "".join(f"<td>{escape(s)}</td>" for s in cells) + "</tr>")
        english_heads = "<th>English label</th><th>English value</th>" if result.english_data is not None else ""
        title = escape(f"{Path(result.file).name} · page {result.page}")
        review = f"""<!doctype html><meta charset="utf-8"><title>{title}</title>
<style>body{{font:16px system-ui;margin:1rem}}main{{display:grid;grid-template-columns:1fr 1fr;gap:1rem}}
img{{width:100%}}td,th{{padding:.35rem;text-align:left;border-bottom:1px solid #ccc}}
td{{white-space:pre-wrap;overflow-wrap:anywhere}}@media(max-width:850px){{main{{display:block}}}}</style>
<h1>{title}</h1><p><a href="annotations.json">Annotations and model-call log (JSON)</a></p>
<main><a href="page.png"><img src="page.png" alt="Upright source page"></a>
<table><thead><tr><th>Field key</th><th>Original label</th><th>Extracted text</th>{english_heads}</tr></thead>
<tbody>{''.join(rows)}</tbody></table></main>"""
        review_path = path / "review.html"
        review_path.write_text(review, encoding="utf-8")
        return str(review_path.resolve())


class LoggedReader:
    """Record inputs at the reader boundary, including fallback and targeted requests."""
    def __init__(self, model, page_log):
        self.model = model
        self.log = page_log

    def _call(self, method, prompt, images, system, *args, **kwargs):
        entry = {"method": method, "images": [], "prompt": prompt}
        self.log.calls.append(entry)
        for index, image in enumerate(images, 1):
            filename = f"call-{len(self.log.calls):02d}-image-{index}.png"
            try:
                image.save(self.log.path / filename)
            except OSError as exc:
                entry["image_log_error"] = type(exc).__name__
            else:
                entry["images"].append(filename)
        try:
            response = getattr(self.model, method)(prompt, images, system, *args, **kwargs)
        except Exception as exc:
            entry["error"] = type(exc).__name__
            raise
        entry["response"] = response
        return response

    def generate_json(self, prompt, images, system, *args, **kwargs):
        return self._call("generate_json", prompt, images, system, *args, **kwargs)

    def generate_schema_json(self, prompt, images, system, *args, **kwargs):
        return self._call("generate_schema_json", prompt, images, system, *args, **kwargs)
