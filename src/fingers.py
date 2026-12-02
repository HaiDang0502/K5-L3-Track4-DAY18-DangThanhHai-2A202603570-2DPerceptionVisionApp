"""Đếm ngón tay đang giơ từ 21 điểm bàn tay.

Luật (không phụ thuộc hướng xoay của tay):
  * ngón trỏ..út giơ khi  |đầu ngón - cổ tay| / |khớp PIP - cổ tay| > t_finger
  * ngón cái giơ khi      |đầu ngón cái - gốc ngón út| / |gốc ngón cái - gốc ngón út| > t_thumb
Hai ngưỡng được dò trên TẬP TRAIN (nhãn số ngón lấy từ tên video), lưu ở models/count_rule.json.

    python src/fingers.py      # dò ngưỡng trên train, in độ chính xác train
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RULE = ROOT / "models" / "count_rule.json"
DEFAULT = {"t_finger": 1.15, "t_thumb": 1.25}
TIPS, PIPS = [8, 12, 16, 20], [6, 10, 14, 18]


def ratios(k):
    """k: mảng (21, 2) theo pixel. Trả về 5 tỉ lệ: [cái, trỏ, giữa, áp út, út]."""
    k = np.asarray(k, float)[:, :2]
    d = lambda a, b: float(np.linalg.norm(k[a] - k[b])) + 1e-6
    thumb = d(4, 17) / d(2, 17)
    return [thumb] + [d(t, 0) / d(p, 0) for t, p in zip(TIPS, PIPS)]


def fingers_up(k, rule=None):
    r = rule or load_rule()
    q = ratios(k)
    return [q[0] > r["t_thumb"]] + [x > r["t_finger"] for x in q[1:]]


def count(k, rule=None):
    return int(sum(fingers_up(k, rule)))


def load_rule():
    if RULE.exists():
        return json.loads(RULE.read_text())
    return DEFAULT


def fit(samples):
    """samples: list (kpts_pixel, số ngón đúng). Dò lưới hai ngưỡng, chọn độ chính xác cao nhất."""
    R = np.array([ratios(k) for k, _ in samples])
    y = np.array([n for _, n in samples])
    best = (-1, None)
    for tf in np.arange(0.80, 1.80, 0.01):
        fin = (R[:, 1:] > tf).sum(1)
        for tt in np.arange(0.50, 2.50, 0.01):
            acc = float(((R[:, 0] > tt) + fin == y).mean())
            if acc > best[0]:
                best = (acc, {"t_finger": round(float(tf), 2), "t_thumb": round(float(tt), 2)})
    return best


def main():
    import csv
    import cv2
    from common import DATASET, read_label

    samples = []
    with open(DATASET / "meta.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] != "train":
                continue
            stem = r["image"].rsplit(".", 1)[0]
            k = read_label(DATASET / "labels" / "train" / f"{stem}.txt")
            h, w = cv2.imread(str(DATASET / "images" / "train" / r["image"])).shape[:2]
            if k and all(v > 0 for *_, v in k):
                samples.append(([[x * w, y * h] for x, y, _ in k], int(r["count"])))
    acc, rule = fit(samples)
    rule["fit_on"] = f"train, {len(samples)} ảnh có đủ 21 điểm"
    rule["train_acc"] = round(acc, 3)
    RULE.parent.mkdir(exist_ok=True)
    RULE.write_text(json.dumps(rule, ensure_ascii=False, indent=2))
    print(f"Ngưỡng dò trên train: {rule}  -> {RULE}")


if __name__ == "__main__":
    main()
