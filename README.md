# OCRAgent

Template-driven, agent-assisted extraction of handwritten newborn-screening forms to structured JSON using **100% local Vision-Language Models** (Apple Silicon **MLX**, **Ollama / llama.cpp**, or **vLLM**).

Built for clinical / preclinical child screening cards across multiple countries, languages, file formats (PDF, multi-page/fax TIFF, HEIC, JPEG, PNG), and arbitrary page orientations—with **zero cloud calls** (HIPAA / GDPR / LGPD friendly) and **no human-in-the-loop bottleneck**.

---

## Architecture

The hot path is a **deterministic pipeline**; agentic loops are bounded and used only where they pay off (dispute adjudication and offline template onboarding):

```
Document (PDF / TIFF / HEIC / JPG / PNG, any rotation)
  │
  ▼
1. Loader & Normaliser ──► multi-page split, AcroForm capture, EXIF + DPI upscale
  │
  ▼
2. Template ID & Registration ──► 4-rotation SIFT + RANSAC homography against reference
  │                               (fallback: VLM classification + printed anchor matching)
  ├── unknown form ──► Generic VLM KV mode (all fields marked low_confidence)
  │
  ▼
3. Multi-Reader Extraction
  ├── Reader A: Whole-page VLM pass (N votes: greedy + sampled)
  ├── Reader B: High-res per-field crop VLM pass (with HSV printed-ink colour dropout)
  ├── Reader C: Independent OCR specialist (PaddleOCR-VL) on text crops [optional in max mode]
  └── Reader D: Classical CV mark/ink detector on option boxes & empty fields
  │
  ▼
4. Reconcile & Validate
  ├── Type normalisers (locale-aware dates → ISO, military times → HH:MM, phones, choices)
  ├── Weighted cross-family voting
  ├── Hard validators (Brazilian CPF & Cartão SUS / CNS checksums, US ZIP, BR CEP, DE PLZ, ranges)
  └── Cross-field rules (e.g. collection_date >= birth_date — flags anomalies, never silently "fixes")
  │
  ├── independent families agree + valid ──► status = "verified"
  │
  ▼ (disagreement / validator error / overwrite uncertainty)
5. Escalation & Adjudication (`ladder` or bounded `react` agent with zoom/dropout/binarize/model review)
  │
  ▼
Output JSON (`data` flat map + per-field `status`, `confidence`, `alternatives`, `flags`, `sources`)
```

### Why no LangChain / LangGraph?
Pure Python + Pydantic + `mlx-vlm` / `httpx` keeps dependencies minimal, prompts transparent, and execution deterministic and auditable. The pipeline is a clean Python DAG (`src/ocragent/pipeline.py`) and the bounded ReAct adjudicator (`src/ocragent/agents/adjudicator.py`) is ~100 lines of inspectable code.

---

## Included Templates (4 Regions, 3 Languages)

| Template ID | Region / Form | Locale | Fields | Key Challenges Handled |
|---|---|---|---|---|
| `us_ne_care` | Nebraska Newborn Screening (CARE Form) | `en-US` | 40 | Values written *above* printed labels; struck-out text (`x: true`); vertical serial |
| `us_oh_nbs` | Ohio Dept. of Health Newborn Screen | `en-US` | 55 | Numbered red comb boxes with printed ghost labels (HSV red dropout); overwritten digits (`33 → 29`); filled bubbles |
| `de_hd_nbs` | Neugeborenenscreening Heidelberg | `de-DE` | 29 | Pink comb frames; German `ß` / umlauts; `DD.MM.YY` dates; blank fields |
| `br_hmipv` | HMIPV Triagem Neonatal (Porto Alegre / RS) | `pt-BR` | 28 | Comb boxes + cursive; **circles, X, AND strikethrough all mean selected**; CPF & CNS check-digit validation; birth > collection date anomaly flagging |

All templates map local labels onto one shared canonical key dictionary ([`schema/master_schema.yaml`](schema/master_schema.yaml)) so downstream data-entry systems receive a uniform JSON schema across regions.

For unfamiliar layouts, set `reading.structured_unknown_forms: true` in `config/settings.local.yaml` to enable the experimental document reader. Recognized purchase-order titles produce `data.header` and `data.line_items` per page. Other titles produce a header and tables with ordered columns and rows. Read `meta.unknown_reader` to distinguish these outputs from the label-pair fallback. All extracted values have low confidence.

Unknown-form results preserve the source extraction in `data`, `native_data`, and `fields`. The English layer adds `english_data`, keyed by the same field IDs as `fields` (including row and column indices). Each entry contains an English label and value. Translation uses text-only calls to the configured primary model. A missing or rejected translation appears as null and sets `meta.english_translation.status` to `partial`. Set `reading.translate_unknown_to_english: false` to skip those calls. Enable `output.unknown_annotation_dir` to see both languages next to the page image in the local HTML review.

---

## Quick Start on Apple Silicon Mac

### 1. Install
```bash
git clone https://github.com/adityasingh1993/OCRAgent.git
cd OCRAgent

python3.12 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[mlx,dev]"
```

### 2. Verify environment & models
Default [`config/settings.yaml`](config/settings.yaml) uses `mlx-community/Qwen3.5-9B-8bit` for all three modes. Max reuses the primary model for adjudication. The separate OCR reader is disabled. In-process MLX requests disable thinking to keep the response budget available for extraction.

For an existing installation, activate the virtual environment and run `python -m pip install -U -e ".[mlx]"`. Check `config/settings.local.yaml` or `OCRAGENT_SETTINGS` for overrides that still select older models.

Run the health check (downloads models from Hugging Face on first run):
```bash
ocragent doctor
ocragent template list
ocragent template check
```

### 3. Extract forms to JSON
Place your images / PDFs / TIFFs in a local folder (note: `dataset/`, `outputs/`, `groundtruth/`, `assets/`, and image files are git-ignored so patient data is never committed):

```bash
# Maximum accuracy mode (3 page votes + crop verification + same-model adjudication)
ocragent extract /path/to/forms --out outputs --mode max -v

# Faster modes:
#   --mode accurate   (3 page votes + crop verification on disagreements, primary model only)
#   --mode fast       (single whole-page pass)
```

Each page produces `outputs/<filename>.p<page>.json` plus `outputs/summary.json`.

### 4. Enable geometric registration & per-field ROIs
All 4 included templates (`us_ne_care`, `us_oh_nbs`, `de_hd_nbs`, `br_hmipv`) already ship with **100% of field and option `roi` coordinates populated** (`152/152` fields) plus a **5-class ONNX Mark Classifier CNN** ([`models/mark_cnn.onnx`](models/mark_cnn.onnx), trained purely on synthetic OpenCV checkboxes/bubbles/word-boxes and executed via `cv2.dnn` with zero PyTorch/onnxruntime dependency).

To activate geometric SIFT registration locally (since patient form images are never stored in git), synthesize local reference blanks in git-ignored `assets/` from 2+ filled scans per region:
```bash
ocragent template make-blank us_ne_care /path/to/ne_1.jpeg /path/to/ne_2.jpeg
ocragent template make-blank us_oh_nbs  /path/to/oh_1.jpeg /path/to/oh_2.jpeg
ocragent template make-blank de_hd_nbs  /path/to/de_1.jpeg /path/to/de_2.jpeg
ocragent template make-blank br_hmipv   /path/to/br_1.jpeg /path/to/br_2.jpeg

# Optional visual check of aligned ROIs:
ocragent template preview us_oh_nbs --out outputs/ohio_rois.png
```
With `assets/<id>_v1_ref.png` present, incoming scans in any rotation (`0°/90°/180°/270°`) or phone perspective are warped onto the canonical frame via SIFT + RANSAC homography before cropping, and checkboxes/bubbles are scored deterministically by `mark_cnn.onnx`.

### 5. Evaluate accuracy & calibrate confidence thresholds
Create `<image_stem>.json` files in `groundtruth/`:
```json
{
  "template": "us_ne_care",
  "fields": {
    "form.serial_number": "NE24001898",
    "baby.last_name": "Nickels",
    "baby.birth_date": "03/22/25"
  }
}
```
Then score and fit Leave-One-Form-Out calibrated thresholds:
```bash
ocragent eval --pred outputs --gt groundtruth
ocragent calibrate --pred outputs --gt groundtruth --target-precision 0.995 --write-yaml config/calibrated.yaml
```
Writes `outputs/eval_report.md`, `outputs/errors.csv`, and `outputs/calibration_report.md` (out-of-sample `verified` precision, coverage, and per-category thresholds).

Use fresh extraction JSON for calibration. Older JSON contributes only fields already marked `verified`. A fitted threshold above 1 disables verification for a category when the calibration sample cannot meet the requested precision. Review held-out precision and coverage before applying thresholds.

### Reconciling readings and retrying uncertain fields

On a registered form, a confident positive CNN or reference-difference reading with complete option coordinates takes priority. OCRAgent retains conflicting readings for review and skips escalation and retries for these marks. The page reads share one vote. Crops, escalation tools and agent decisions from the same model share one additional vote. A separate OCR model has up to 0.8 votes.

Conflicting valid dates stay unverified. The default `decision.max_collection_age_days` setting flags both dates for review when collection is more than 30 days after birth. This is a configurable data-quality check. It does not infer a replacement date. Set it to `null` to disable the interval check.

The shipped configuration enables `adjudicator.printed_label_retry`. Use `--no-printed-label-retry` to disable it. A retry asks about one printed label on the whole page. Valid readings need a distinct alternative supported by the mark detector or OCR. For disputed dates the reread can select a single existing alternative and the field remains flagged. Blank fields need visible ink or an existing option mark before the model is called.

Use `ocragent extract /path/to/forms --mode fast --printed-label-retry --out outputs/printed_label` to test the printed-label prompt after extraction. It requires a `found` response. Filling a blank text field requires a registered reference and at least 1.5% changed pixels in the field area. Filling a blank choice requires a matching mark reading. The threshold is experimental.

```bash
ocragent extract /path/to/forms --mode fast --whole-page-retry --out outputs/whole_page_retry
ocragent extract /path/to/forms --mode accurate --whole-page-retry --out outputs/accurate_whole_page_retry
```

The explicit `--whole-page-retry` flag selects the alternative generic prompt. To use it in YAML, set `adjudicator.whole_page_retry` to `true` and `adjudicator.printed_label_retry` to `false`. Both retry modes run after the selected extraction mode, retain earlier readings and keep replacements at low confidence.

OCRAgent reuses the prepared page image across retries. Ollama and other HTTP backends still receive the image with each request. MLX reuses one temporary image file per page and shares a vision feature cache across retries when the installed MLX-VLM version supports it.

---

## Running with `mlx_vlm.server`, Ollama, or vLLM

Any OpenAI-compatible vision server works via `backend: openai`. Create `config/settings.local.yaml` (git-ignored):

**Option A — Separate `mlx_vlm.server` ports (optional multi-model setup for machines with enough memory):**
```bash
# Terminal 1 (primary 9B)
mlx_vlm.server --port 8111
# Terminal 2 (OCR specialist)
mlx_vlm.server --port 8112
# Terminal 3 (optional 32B escalation)
mlx_vlm.server --port 8113
```
```yaml
backend: openai
openai:
  base_url: http://localhost:8111/v1
  primary_url: http://localhost:8111/v1
  ocr_url: http://localhost:8112/v1
  escalation_url: http://localhost:8113/v1
  api_key: local
models:
  primary: mlx-community/Qwen3.5-9B-8bit
  ocr: mlx-community/PaddleOCR-VL-8bit
  escalation: mlx-community/Qwen3-VL-32B-Instruct-4bit   # or null
mode: max
```

**Option B — Single shared server (1 `mlx_vlm.server` port or Ollama):**
```yaml
backend: openai
openai:
  base_url: http://localhost:8111/v1   # or http://localhost:11434/v1 for Ollama
  api_key: local
models:
  primary: mlx-community/Qwen3.5-9B-8bit
  escalation: null
  ocr: null
mode: accurate
```
Or pass CLI flags directly:
```bash
ocragent extract /path/to/forms --backend openai --primary qwen2.5vl:7b --mode fast
```

---

## How to Add a New Region / Form (Step-by-Step)

Adding a hospital or region requires **no model retraining**—only a YAML template file.

1. **Collect samples:** 1 blank form (ideal) or clean filled sample, plus 8–10 filled forms (hold out 5–7 strictly for `ocragent eval`).
2. **Auto-draft the template with the Onboarding Agent:**
   ```bash
   ocragent template draft /path/to/new_form_blank.pdf \
     --id in_aiims_nbs \
     --name "AIIMS Newborn Screening Card" \
     --country IN \
     --locale en-IN \
     --date-format DD/MM/YY
   ```
   This inspects the form, maps fields onto existing keys in `schema/master_schema.yaml` (or proposes new ones), detects mark semantics, and locates initial ROIs into `templates/in_aiims_nbs.draft.yaml`.
3. **Review & refine the YAML (~30–60 min):**
   - Open `templates/in_aiims_nbs.draft.yaml`.
   - Verify canonical `key` names, `type` (`name`, `date`, `time`, `integer`, `phone`, `id`, `postcode`, `state`, `choice`, `multi_choice`, `checkbox`), and `options`.
   - Set `mark_semantics` (`[x, tick, fill, circle, strikethrough]`) for how checkboxes are marked on *this* form.
   - Add `identify.anchors` (2–4 unique printed phrases from the header) and `dropout_colors` if comb boxes use coloured ink.
   - Add `validators` (`cpf`, `cns`, `us_zip`, `br_cep`, `de_plz`, etc.) and `rules` (e.g. `specimen.collection_date >= baby.birth_date`).
4. **Preview ROIs & validate schema:**
   ```bash
   mv templates/in_aiims_nbs.draft.yaml templates/in_aiims_nbs.yaml
   python scripts/build_master_schema.py
   ocragent template check
   ocragent template preview in_aiims_nbs --out outputs/preview.png
   ```
5. **Evaluate on held-out samples:**
   ```bash
   ocragent extract /path/to/new_region_samples --out outputs/new_region
   ocragent eval --pred outputs/new_region --gt groundtruth/new_region
   ```
   The running `Pipeline` hot-reloads modified/added YAML files automatically without restart.

---

## Output JSON Contract

```json
{
  "file": "form_01.jpeg",
  "page": 1,
  "status": "has_low_confidence",
  "template": {
    "id": "us_oh_nbs",
    "version": 1,
    "name": "Ohio Department of Health Newborn Screen",
    "match_method": "registration",
    "match_score": 0.94
  },
  "orientation_deg": 0,
  "registered": true,
  "data": {
    "form.serial_number": "08028334",
    "baby.last_name": "HICKS",
    "baby.gestational_age_weeks": 29,
    "baby.birth_date": "2026-04-04"
  },
  "low_confidence_fields": [],
  "fields": {
    "baby.gestational_age_weeks": {
      "key": "baby.gestational_age_weeks",
      "label": "(6) GEST (WK)",
      "type": "integer",
      "value": 29,
      "raw": "29",
      "status": "verified",
      "confidence": 0.92,
      "alternatives": [33],
      "flags": ["overwritten"],
      "errors": [],
      "sources": [
        {"reader": "page:Qwen3.5-9B-8bit#0", "value": 29, "raw": "29"},
        {"reader": "crop:Qwen3.5-9B-8bit#0", "value": 29, "raw": "29"}
      ],
      "bbox": [0.11, 0.19, 0.21, 0.24]
    }
  },
  "rule_violations": []
}
```

## Running Unit Tests
```bash
pytest -q
```
