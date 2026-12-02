"""Tạo nhãn nháp 21 điểm bằng MediaPipe Hands (zero-shot), ghi định dạng YOLO pose.

Nhãn nháp PHẢI được rà bằng src/review.py; ảnh test và val phải rà 100%.

    python src/autolabel.py            # bỏ qua ảnh đã có nhãn
    python src/autolabel.py --overwrite
"""
import argparse
import csv

import cv2
import mediapipe as mp

from common import FRAMES, LABELS, ROOT, write_label

OUT_CSV = ROOT / "data" / "autolabel.csv"


def detect(hands, img, pad=0.0):
    """Chạy MediaPipe, có thể thêm viền để bắt tay sát mép ảnh. Trả về (kpts, score)."""
    h, w = img.shape[:2]
    px, py = int(w * pad), int(h * pad)
    src = cv2.copyMakeBorder(img, py, py, px, px, cv2.BORDER_CONSTANT, value=(0, 0, 0)) if pad else img
    res = hands.process(cv2.cvtColor(src, cv2.COLOR_BGR2RGB))
    if not res.multi_hand_landmarks:
        return None, 0.0
    H, W = src.shape[:2]
    kpts = []
    for lm in res.multi_hand_landmarks[0].landmark:
        x, y = (lm.x * W - px) / w, (lm.y * H - py) / h
        kpts.append([x, y, 2 if 0 <= x <= 1 and 0 <= y <= 1 else 0])
    return kpts, res.multi_handedness[0].classification[0].score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    images = sorted(FRAMES.glob("*.jpg"))
    rows, miss = [], 0
    with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1,
                                  model_complexity=1, min_detection_confidence=0.3) as hands:
        for p in images:
            lp = LABELS / (p.stem + ".txt")
            if lp.exists() and not args.overwrite:
                continue
            img = cv2.imread(str(p))
            kpts, score = detect(hands, img)
            how = "mp"
            if kpts is None:  # thử lại với viền đen 25%
                kpts, score = detect(hands, img, pad=0.25)
                how = "mp_pad"
            if kpts is None:
                miss += 1
                rows.append({"image": p.name, "detected": 0, "score": 0, "how": ""})
                continue
            write_label(lp, kpts)
            rows.append({"image": p.name, "detected": 1, "score": f"{score:.3f}", "how": how})

    mode = "w" if args.overwrite or not OUT_CSV.exists() else "a"
    with open(OUT_CSV, mode, newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image", "detected", "score", "how"])
        if mode == "w":
            w.writeheader()
        w.writerows(rows)
    print(f"Đã chạy {len(rows)} ảnh: {len(rows) - miss} có nhãn nháp, {miss} MediaPipe không thấy tay.")
    print(f"Chi tiết: {OUT_CSV}. Bước tiếp: python src/review.py")


if __name__ == "__main__":
    main()
