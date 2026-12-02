"""Trích frame từ video bàn tay.

Mỗi video được chia đều thành K đoạn; mỗi đoạn lấy frame nét nhất
(phương sai Laplacian cao nhất) để tránh ảnh nhòe và ảnh gần trùng nhau.

    python src/extract_frames.py D:/Video_dta --per-video 8
"""
import argparse
import csv
from pathlib import Path

import cv2

from common import FRAMES, META, parse_name


def sharpness(img):
    return cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()


def resize_long(img, size):
    h, w = img.shape[:2]
    s = size / max(h, w)
    return img if s >= 1 else cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video_dir")
    ap.add_argument("--per-video", type=int, default=8)
    ap.add_argument("--size", type=int, default=640, help="cạnh dài của ảnh lưu ra")
    ap.add_argument("--trim", type=float, default=0.05, help="bỏ phần đầu/cuối video (tỉ lệ)")
    args = ap.parse_args()

    videos = sorted(p for p in Path(args.video_dir).iterdir()
                    if p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv", ".3gp", ".webm"})
    FRAMES.mkdir(parents=True, exist_ok=True)
    rows = []
    for vp in videos:
        scene, count, hand = parse_name(vp.name)
        stem = f"{scene}_n{count}_{hand}"
        cap = cv2.VideoCapture(str(vp))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        lo, hi = int(n * args.trim), int(n * (1 - args.trim))
        seg = (hi - lo) / args.per_video
        best = {}  # đoạn -> (độ nét, ảnh); chỉ giữ frame nét nhất mỗi đoạn
        i = 0
        ok, img = cap.read()
        while ok:
            if lo <= i < hi:
                k = min(int((i - lo) / seg), args.per_video - 1)
                small = resize_long(img, args.size)
                s = sharpness(small)
                if k not in best or s > best[k][0]:
                    best[k] = (s, small)
            i += 1
            ok, img = cap.read()
        cap.release()
        for k in sorted(best):
            name = f"{stem}_{k:02d}.jpg"
            cv2.imwrite(str(FRAMES / name), best[k][1], [cv2.IMWRITE_JPEG_QUALITY, 92])
            rows.append({"image": name, "scene": scene, "count": count, "hand": hand, "video": vp.name})
        print(f"{vp.name}: {i} frame -> {len(best)} ảnh")

    with open(META, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image", "scene", "count", "hand", "video"])
        w.writeheader()
        w.writerows(rows)
    print(f"Xong: {len(rows)} ảnh trong {FRAMES}, meta ở {META}")


if __name__ == "__main__":
    main()
