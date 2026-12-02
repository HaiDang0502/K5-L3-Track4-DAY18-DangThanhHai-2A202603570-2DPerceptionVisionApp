"""Fine-tune YOLO pose (21 điểm bàn tay) trên dataset/ và lưu bằng chứng ra khỏi runs/.

    python src/train.py                       # cấu hình chính thức
    python src/train.py --epochs 5 --name thu # chạy thử

Sau khi train: models/final.pt (best.pt theo val), docs/train-log.csv (results.csv),
docs/train-args.yaml (toàn bộ cấu hình).
"""
import argparse
import shutil
import time
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26n-pose.pt")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--name", default="hand-pose")
    ap.add_argument("--no-export", action="store_true", help="không chép weights/log ra models/ và docs/")
    args = ap.parse_args()

    data = str((ROOT / "dataset" / "data.yaml").resolve())
    t0 = time.time()
    model = YOLO(args.model)
    model.train(data=data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=args.device, workers=0, seed=0, deterministic=True,
                patience=20, project=str(ROOT / "runs"), name=args.name, exist_ok=True,
                fliplr=0.5,       # lật trái/phải: tay trái <-> tay phải, thứ tự điểm giữ nguyên
                degrees=15,       # tay trong video xoay nhiều
                mosaic=1.0, close_mosaic=5, plots=True)
    save_dir = Path(model.trainer.save_dir)
    mins = (time.time() - t0) / 60
    print(f"Train xong sau {mins:.1f} phút, thư mục: {save_dir}")

    if not args.no_export:
        (ROOT / "models").mkdir(exist_ok=True)
        (ROOT / "docs").mkdir(exist_ok=True)
        shutil.copy2(save_dir / "weights" / "best.pt", ROOT / "models" / "final.pt")
        shutil.copy2(save_dir / "results.csv", ROOT / "docs" / "train-log.csv")
        shutil.copy2(save_dir / "args.yaml", ROOT / "docs" / "train-args.yaml")
        for img in ("results.png", "BoxF1_curve.png", "PoseF1_curve.png"):
            if (save_dir / img).exists():
                shutil.copy2(save_dir / img, ROOT / "docs" / f"train-{img}")
        print("Đã chép models/final.pt, docs/train-log.csv, docs/train-args.yaml")


if __name__ == "__main__":
    main()
