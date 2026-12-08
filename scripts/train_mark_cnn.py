"""Train the 5-class synthetic checkbox / bubble / option-mark CNN and export to ONNX.

Zero patient data is used: all training & validation crops are generated synthetically
with OpenCV (empty boxes/bubbles, boxes with printed labels like S/N/F/M/PRETA, neighbour
edge bleed, hand-drawn X/ticks, filled bubbles, hand-drawn circles around boxes, and
strikethrough selections).

Run with ephemeral PyTorch + ONNX (keeps runtime .venv dependency-free; inference uses
OpenCV's built-in `cv2.dnn.readNetFromONNX`):

    python -m uv run --extra-index-url https://download.pytorch.org/whl/cpu --with torch --with onnx --with opencv-python-headless --with numpy python scripts/train_mark_cnn.py
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

CLASSES = ["empty", "x", "fill", "circle", "strikethrough"]
WORDS_SHORT = ["S", "N", "F", "M", "I", "II", "III", "A", "B", "C", "W"]
WORDS_LONG = ["BRANCA", "PARDA", "PRETA", "OUTROS", "YES", "NO", "INITIAL", "REPEAT", "LEITE MATERNO", "INDEFINIDO"]
FONTS = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_PLAIN]


def _jitter_line(img: np.ndarray, p0: tuple[float, float], p1: tuple[float, float], color: int, thick: int,
                 rng: np.random.Generator) -> None:
    mid = ((p0[0] + p1[0]) / 2 + rng.normal(0, 1.8), (p0[1] + p1[1]) / 2 + rng.normal(0, 1.8))
    pts = np.array([p0, mid, p1], dtype=np.float32)
    # Quadratic Bezier curve in 8 segments for natural pen curvature
    ts = np.linspace(0, 1, 9)
    curve = []
    for t in ts:
        pt = (1 - t) ** 2 * pts[0] + 2 * (1 - t) * t * pts[1] + t ** 2 * pts[2]
        curve.append([int(round(pt[0])), int(round(pt[1]))])
    cv2.polylines(img, [np.array(curve, dtype=np.int32)], False, int(color), max(1, int(thick)), cv2.LINE_AA)


def _synth_sample(label: int, rng: np.random.Generator) -> np.ndarray:
    """Return a (2, 48, 48) float32 tensor: ch0 = raw inverted ink, ch1 = dropout inverted ink."""
    # Vary aspect ratio before resizing to 48x48 so square checkboxes, round bubbles, and wide word boxes are covered
    style = rng.choice(["square", "bubble", "short_word", "wide_word"], p=[0.28, 0.28, 0.24, 0.20])
    if label == 4:  # strikethrough almost always happens on printed word boxes
        style = rng.choice(["wide_word", "short_word"], p=[0.75, 0.25])

    H = int(rng.integers(44, 68))
    W = int(H * rng.uniform(2.0, 4.2)) if style == "wide_word" else int(H * rng.uniform(0.85, 1.35))

    bg = int(rng.integers(232, 256))
    raw = np.full((H, W), bg, dtype=np.float32)
    # Slight illumination gradient
    gx = np.linspace(rng.uniform(-8, 8), rng.uniform(-8, 8), W, dtype=np.float32)[None, :]
    gy = np.linspace(rng.uniform(-8, 8), rng.uniform(-8, 8), H, dtype=np.float32)[:, None]
    raw = np.clip(raw + gx + gy, 190, 255).astype(np.uint8)
    drop = raw.copy()

    # Box / bubble geometry inside ~22% padding margin (with random jitter)
    px = rng.uniform(0.14, 0.26)
    py = rng.uniform(0.14, 0.26)
    dx, dy = rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05)
    x0 = int(round((px + dx) * W))
    x1 = int(round((1.0 - px + dx) * W))
    y0 = int(round((py + dy) * H))
    y1 = int(round((1.0 - py + dy) * H))
    x0, x1 = max(2, x0), min(W - 3, max(x0 + 10, x1))
    y0, y1 = max(2, y0), min(H - 3, max(y0 + 10, y1))

    colored_box = rng.random() < 0.45  # red/pink outline that disappears in dropout channel
    box_col = int(rng.integers(70, 165))
    box_thick = int(rng.choice([1, 1, 2]))

    if style == "bubble":
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        rx, ry = max(4, (x1 - x0) // 2), max(4, (y1 - y0) // 2)
        cv2.ellipse(raw, (cx, cy), (rx, ry), 0, 0, 360, box_col, box_thick, cv2.LINE_AA)
        if not colored_box:
            cv2.ellipse(drop, (cx, cy), (rx, ry), 0, 0, 360, box_col, box_thick, cv2.LINE_AA)
    else:
        cv2.rectangle(raw, (x0, y0), (x1, y1), box_col, box_thick)
        if not colored_box:
            cv2.rectangle(drop, (x0, y0), (x1, y1), box_col, box_thick)

    # Printed text inside word boxes, or adjacent caption edge bleed next to square/bubble
    if style in ("short_word", "wide_word"):
        word = rng.choice(WORDS_SHORT if style == "short_word" else WORDS_LONG)
        font = int(rng.choice(FONTS))
        t_col = int(rng.integers(35, 110))
        bw, bh = max(8, x1 - x0 - 4), max(8, y1 - y0 - 4)
        scale = 0.35
        for sc in (0.9, 0.75, 0.6, 0.5, 0.42, 0.35, 0.28):
            (tw, th), _ = cv2.getTextSize(word, font, sc, 1)
            if tw <= bw and th <= bh:
                scale = sc
                break
        (tw, th), _ = cv2.getTextSize(word, font, scale, 1)
        tx = x0 + max(1, (x1 - x0 - tw) // 2)
        ty = y0 + max(th, (y1 - y0 + th) // 2)
        cv2.putText(raw, word, (tx, ty), font, scale, t_col, 1, cv2.LINE_AA)
        cv2.putText(drop, word, (tx, ty), font, scale, t_col, 1, cv2.LINE_AA)
    elif rng.random() < 0.45:
        # Adjacent printed label letters right at the right edge (e.g. "[] Yes", "o MALE")
        cap = rng.choice(["YES", "NO", "MALE", "Pass", "Privat"])
        c_col = int(rng.integers(40, 115))
        cv2.putText(raw, cap, (min(W - 2, x1 + int(rng.integers(2, 6))), (y0 + y1) // 2 + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, c_col, 1, cv2.LINE_AA)
        cv2.putText(drop, cap, (min(W - 2, x1 + int(rng.integers(2, 6))), (y0 + y1) // 2 + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, c_col, 1, cv2.LINE_AA)

    # Occasional neighbour-box edge bleed on the extreme left/right 7% border (hard negative!)
    if rng.random() < 0.25:
        b_col = int(rng.integers(30, 120))
        if rng.random() < 0.5:
            cv2.rectangle(raw, (0, y0), (max(1, int(0.07 * W)), y1), b_col, -1)
            cv2.rectangle(drop, (0, y0), (max(1, int(0.07 * W)), y1), b_col, -1)
        else:
            cv2.rectangle(raw, (min(W - 1, int(0.93 * W)), y0), (W - 1, y1), b_col, -1)
            cv2.rectangle(drop, (min(W - 1, int(0.93 * W)), y0), (W - 1, y1), b_col, -1)

    # Draw the handwritten mark on BOTH raw and drop channels
    pen_col = int(rng.integers(15, 115))
    pen_thick = int(rng.choice([1, 2, 2, 3, 3, 4]))
    bw, bh = x1 - x0, y1 - y0

    if label == 1:  # X or tick/checkmark
        for canvas in (raw, drop):
            pass
        if rng.random() < 0.72:  # X
            ext_x = bw * rng.uniform(-0.12, 0.28)
            ext_y = bh * rng.uniform(-0.10, 0.28)
            p_tl = (x0 - ext_x + rng.normal(0, 1.5), y0 - ext_y + rng.normal(0, 1.5))
            p_br = (x1 + ext_x + rng.normal(0, 1.5), y1 + ext_y + rng.normal(0, 1.5))
            p_tr = (x1 + ext_x + rng.normal(0, 1.5), y0 - ext_y + rng.normal(0, 1.5))
            p_bl = (x0 - ext_x + rng.normal(0, 1.5), y1 + ext_y + rng.normal(0, 1.5))
            for c in (raw, drop):
                _jitter_line(c, p_tl, p_br, pen_col, pen_thick, rng)
                _jitter_line(c, p_tr, p_bl, pen_col, pen_thick, rng)
        else:  # tick / checkmark
            p_start = (x0 + bw * rng.uniform(0.05, 0.25), y0 + bh * rng.uniform(0.40, 0.65))
            p_knee = (x0 + bw * rng.uniform(0.32, 0.55), y0 + bh * rng.uniform(0.70, 0.95))
            p_end = (x0 + bw * rng.uniform(0.80, 1.25), y0 - bh * rng.uniform(-0.10, 0.30))
            for c in (raw, drop):
                _jitter_line(c, p_start, p_knee, pen_col, pen_thick, rng)
                _jitter_line(c, p_knee, p_end, pen_col, pen_thick, rng)

    elif label == 2:  # filled / shaded bubble or box
        cx = int(round((x0 + x1) / 2 + rng.normal(0, bw * 0.08)))
        cy = int(round((y0 + y1) / 2 + rng.normal(0, bh * 0.08)))
        rx = max(3, int(round(bw * rng.uniform(0.28, 0.52))))
        ry = max(3, int(round(bh * rng.uniform(0.28, 0.52))))
        if rng.random() < 0.65:
            for c in (raw, drop):
                cv2.ellipse(c, (cx, cy), (rx, ry), rng.uniform(0, 180), 0, 360, pen_col, -1, cv2.LINE_AA)
        else:  # dense scribble fill
            pts = []
            for k in range(int(rng.integers(7, 14))):
                px_k = cx + rng.uniform(-rx, rx)
                py_k = cy + (-ry if k % 2 == 0 else ry) * rng.uniform(0.6, 1.05)
                pts.append([int(round(px_k)), int(round(py_k))])
            arr = np.array(pts, dtype=np.int32)
            for c in (raw, drop):
                cv2.polylines(c, [arr], False, pen_col, max(2, pen_thick), cv2.LINE_AA)

    elif label == 3:  # hand-drawn circle / oval around box or option
        cx = (x0 + x1) / 2 + rng.normal(0, bw * 0.05)
        cy = (y0 + y1) / 2 + rng.normal(0, bh * 0.05)
        rx = bw * rng.uniform(0.42, 0.64)
        ry = bh * rng.uniform(0.42, 0.66)
        ang0 = rng.uniform(0, 2 * math.pi)
        turns = rng.uniform(0.92, 1.35)
        steps = 28
        pts = []
        for k in range(steps + 1):
            th = ang0 + turns * 2 * math.pi * (k / steps)
            r_jit = 1.0 + 0.06 * math.sin(3 * th + rng.uniform(0, 3))
            px_k = cx + rx * r_jit * math.cos(th)
            py_k = cy + ry * r_jit * math.sin(th)
            pts.append([int(round(px_k)), int(round(py_k))])
        arr = np.array(pts, dtype=np.int32)
        for c in (raw, drop):
            cv2.polylines(c, [arr], False, pen_col, pen_thick, cv2.LINE_AA)

    elif label == 4:  # strikethrough across printed option word
        n_lines = 1 if rng.random() < 0.78 else 2
        for _ in range(n_lines):
            p0 = (x0 + bw * rng.uniform(-0.08, 0.12), y0 + bh * rng.uniform(0.18, 0.82))
            p1 = (x0 + bw * rng.uniform(0.88, 1.08), y0 + bh * rng.uniform(0.18, 0.82))
            for c in (raw, drop):
                _jitter_line(c, p0, p1, pen_col, pen_thick, rng)

    # Blur + noise (simulating WhatsApp JPEG & scanner PSF)
    if rng.random() < 0.5:
        raw = cv2.GaussianBlur(raw, (3, 3), 0.6)
        drop = cv2.GaussianBlur(drop, (3, 3), 0.6)
    noise = rng.normal(0, rng.uniform(1.5, 6.5), size=(H, W)).astype(np.float32)
    raw = np.clip(raw.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    drop = np.clip(drop.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    r48 = cv2.resize(raw, (48, 48), interpolation=cv2.INTER_AREA)
    d48 = cv2.resize(drop, (48, 48), interpolation=cv2.INTER_AREA)
    ch0 = (255.0 - r48.astype(np.float32)) / 255.0
    ch1 = (255.0 - d48.astype(np.float32)) / 255.0
    return np.stack([ch0, ch1], axis=0)


class MarkCNN(nn.Module):
    def __init__(self, n_classes: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2, 20, 3, padding=1, bias=False),
            nn.BatchNorm2d(20),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 24x24
            nn.Conv2d(20, 40, 3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 12x12
            nn.Conv2d(40, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 6x6
            nn.Conv2d(64, 80, 3, padding=1, bias=False),
            nn.BatchNorm2d(80),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(3),  # 6x6 -> 2x2 spatial quadrants (standard ONNX AveragePool for cv2.dnn)
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.15),
            nn.Linear(80 * 4, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(x))


def build_dataset(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    probs = [0.32, 0.20, 0.18, 0.15, 0.15]
    ys = rng.choice(len(CLASSES), size=n, p=probs)
    xs = np.stack([_synth_sample(int(y), rng) for y in ys], axis=0)
    return torch.from_numpy(xs), torch.from_numpy(ys.astype(np.int64))


def main() -> None:
    random.seed(42)
    torch.manual_seed(42)
    print("Generating 24,000 synthetic training crops + 3,000 validation crops...")
    x_tr, y_tr = build_dataset(24000, seed=42)
    x_va, y_va = build_dataset(3000, seed=999)

    model = MarkCNN(len(CLASSES))
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    epochs = 14
    bs = 128
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(x_tr))
        tr_loss = 0.0
        for i in range(0, len(x_tr), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            out = model(x_tr[idx])
            loss = loss_fn(out, y_tr[idx])
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * len(idx)
        sched.step()

        model.eval()
        with torch.no_grad():
            logits = model(x_va)
            preds = logits.argmax(dim=1)
            acc = float((preds == y_va).float().mean().item())
        if ep in (1, 5, 10, epochs):
            print(f"epoch {ep:2d}/{epochs}  loss={tr_loss / len(x_tr):.4f}  val_acc={acc:.2%}")

    # Per-class validation accuracy
    model.eval()
    with torch.no_grad():
        preds = model(x_va).argmax(dim=1)
        for ci, cname in enumerate(CLASSES):
            mask = y_va == ci
            cacc = float((preds[mask] == ci).float().mean().item())
            print(f"  class {cname:14s}: {cacc:.2%}")

    out_dir = Path(__file__).resolve().parents[1] / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "mark_cnn.onnx"
    dummy = torch.zeros(1, 2, 48, 48, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=13,
        dynamo=False,
    )
    # Verify OpenCV cv2.dnn loads and matches PyTorch output
    net = cv2.dnn.readNetFromONNX(str(onnx_path))
    test_np = x_va[:1].numpy()
    net.setInput(test_np)
    cv_out = net.forward()
    with torch.no_grad():
        pt_out = model(x_va[:1]).numpy()
    max_diff = float(np.max(np.abs(cv_out - pt_out)))
    print(f"Exported {onnx_path} ({onnx_path.stat().st_size / 1024:.1f} KB), cv2.dnn max_diff={max_diff:.2e}")
    assert max_diff < 1e-4, f"ONNX mismatch: {max_diff}"


if __name__ == "__main__":
    main()
