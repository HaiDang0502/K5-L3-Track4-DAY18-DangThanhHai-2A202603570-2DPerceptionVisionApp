"""Chia train/val/test theo bối cảnh và tạo dataset YOLO pose.

    python src/make_dataset.py

Chia: s0, s1, s2 -> train; s3 -> val; s4 -> test (xem SPLIT trong common.py).
Ảnh val/test phải được rà hết bằng src/review.py; ảnh đánh dấu drop bị loại.
"""
import argparse
import collections
import csv
import shutil

from common import DATASET, FRAMES, LABELS, REVIEW, ROOT, SPLIT, parse_name, read_label

YAML = """# Bàn tay 21 điểm (thứ tự MediaPipe). Chia theo bối cảnh: {split}
train: images/train
val: images/val
test: images/test
kpt_shape: [21, 3]
flip_idx: [{flip}]
names:
  0: hand
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-unreviewed", action="store_true",
                    help="chỉ để chạy thử; bài nộp cần rà hết val/test")
    args = ap.parse_args()

    status = {}
    if REVIEW.exists():
        with open(REVIEW, encoding="utf-8") as f:
            status = {r["image"]: r["status"] for r in csv.DictReader(f)}

    plan, problems = [], []
    for p in sorted(FRAMES.glob("*.jpg")):
        scene, count, hand = parse_name(p.name)
        split = SPLIT[scene]
        st = status.get(p.name, "")
        lp = LABELS / (p.stem + ".txt")
        if st == "drop":
            continue
        if split in ("val", "test") and not st:
            problems.append(p.name)
            if not args.allow_unreviewed:
                continue
        if read_label(lp) is None:
            if split in ("val", "test"):
                problems.append(p.name + " (chưa có nhãn)")
            continue
        plan.append((p, lp, split, scene, count, hand, st or "unreviewed"))

    if problems and not args.allow_unreviewed:
        print(f"Còn {len(problems)} ảnh val/test chưa rà hoặc chưa có nhãn, ví dụ: {problems[:5]}")
        print("Chạy: python src/review.py --split test   rồi   --split val")
        raise SystemExit(1)

    for sub in ("images", "labels"):
        if (DATASET / sub).exists():
            shutil.rmtree(DATASET / sub)
    rows, table = [], collections.Counter()
    for p, lp, split, scene, count, hand, st in plan:
        for sub, src in (("images", p), ("labels", lp)):
            d = DATASET / sub / split
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, d / src.name)
        rows.append({"image": p.name, "split": split, "scene": scene, "count": count, "hand": hand, "review": st})
        table[(split, "anh")] += 1
        table[(split, f"n{count}")] += 1

    with open(DATASET / "meta.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    split_txt = ", ".join(f"{s}->{t}" for s, t in SPLIT.items())
    (DATASET / "data.yaml").write_text(
        YAML.format(split=split_txt, flip=", ".join(map(str, range(21)))), encoding="utf-8")

    lines = ["tap    anh   " + "  ".join(f"n{i}" for i in range(6)) + "   review(ok/fixed/unreviewed)"]
    for split in ("train", "val", "test"):
        rv = collections.Counter(r["review"] for r in rows if r["split"] == split)
        lines.append(f"{split:<6}{table[(split, 'anh')]:>4}  " + "  ".join(f"{table[(split, f'n{i}')]:>2}" for i in range(6))
                     + f"   {rv['ok']}/{rv['fixed']}/{rv['unreviewed']}")
    drops = sum(1 for v in status.values() if v == "drop")
    lines.append(f"bo (drop): {drops}")
    out = ROOT / "docs" / "data-split.txt"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nĐã tạo {DATASET / 'data.yaml'}; bảng chia lưu ở {out}")


if __name__ == "__main__":
    main()
