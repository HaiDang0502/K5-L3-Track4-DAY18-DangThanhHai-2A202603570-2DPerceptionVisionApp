"""Thí nghiệm 2: phân loại trực tiếp số ngón (0-5) từ ảnh bằng YOLO classification.

Dùng đúng cách chia và danh sách ảnh của dataset/ (meta.csv), nhãn = số ngón trong tên video.

    python src/train_cls.py
-> models/count_cls.pt, docs/train-cls-log.csv
"""
import argparse
import csv
import shutil
import time
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "dataset"
DST = ROOT / "dataset_cls"


def build():
    if DST.exists():
        shutil.rmtree(DST)
    n = 0
    with open(SRC / "meta.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = DST / r["split"] / r["count"]
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(SRC / "images" / r["split"] / r["image"], d / r["image"])
            n += 1
    print(f"dataset_cls: {n} ảnh")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26n-cls.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    build()
    t0 = time.time()
    model = YOLO(args.model)
    model.train(data=str(DST), epochs=args.epochs, imgsz=args.imgsz, batch=16, device=args.device,
                workers=0, seed=0, deterministic=True, patience=15,
                project=str(ROOT / "runs"), name="count-cls", exist_ok=True,
                fliplr=0.5, degrees=15)
    save_dir = Path(model.trainer.save_dir)
    print(f"Train xong sau {(time.time() - t0) / 60:.1f} phút, thư mục: {save_dir}")
    shutil.copy2(save_dir / "weights" / "best.pt", ROOT / "models" / "count_cls.pt")
    shutil.copy2(save_dir / "results.csv", ROOT / "docs" / "train-cls-log.csv")
    shutil.copy2(save_dir / "args.yaml", ROOT / "docs" / "train-cls-args.yaml")
    print("Đã chép models/count_cls.pt, docs/train-cls-log.csv")


if __name__ == "__main__":
    main()
