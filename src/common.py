"""Hằng số và hàm dùng chung cho pipeline dữ liệu bàn tay."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRAMES = ROOT / "data" / "frames"          # ảnh trích từ video
LABELS = ROOT / "data" / "labels"          # nhãn YOLO pose (21 điểm)
META = ROOT / "data" / "meta.csv"          # ảnh, bối cảnh, số ngón, tay
REVIEW = ROOT / "data" / "review.csv"      # kết quả rà nhãn: ok / drop
DATASET = ROOT / "dataset"

# Chia theo bối cảnh: mọi frame của một bối cảnh nằm chung một tập.
SPLIT = {"s0": "train", "s1": "train", "s2": "train", "s3": "val", "s4": "test"}

NAME_RE = re.compile(r"(s\d+)_n(\d)_([lr])", re.I)

# Thứ tự 21 điểm giống MediaPipe Hands và dataset hand-keypoints của Ultralytics.
N_KPT = 21
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
         (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
         (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
FINGER_COLORS = [(255, 255, 255), (0, 128, 255), (0, 255, 0), (255, 128, 0),
                 (255, 0, 255), (0, 255, 255)]  # cổ tay, cái, trỏ, giữa, áp út, út (BGR)


def kpt_color(i: int):
    return FINGER_COLORS[0 if i == 0 else (i - 1) // 4 + 1]


def parse_name(name: str):
    """'s1_n3_r_05.jpg' -> ('s1', 3, 'r')."""
    m = NAME_RE.search(name)
    if not m:
        raise ValueError(f"tên file không đúng mẫu sX_nY_(l|r): {name}")
    return m.group(1).lower(), int(m.group(2)), m.group(3).lower()


def read_label(path: Path):
    """Trả về list 21 điểm [x, y, v] theo pixel chuẩn hoá 0-1, hoặc None."""
    if not path.exists():
        return None
    parts = path.read_text().split()
    if len(parts) != 5 + 3 * N_KPT:
        return None
    vals = list(map(float, parts[5:]))
    return [[vals[3 * i], vals[3 * i + 1], int(vals[3 * i + 2])] for i in range(N_KPT)]


def write_label(path: Path, kpts, pad: float = 0.10):
    """Ghi nhãn YOLO pose; box bao các điểm thấy được, nới thêm `pad`."""
    vis = [(x, y) for x, y, v in kpts if v > 0]
    xs, ys = [p[0] for p in vis], [p[1] for p in vis]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    w, h = x1 - x0, y1 - y0
    x0, x1 = max(0.0, x0 - pad * w), min(1.0, x1 + pad * w)
    y0, y1 = max(0.0, y0 - pad * h), min(1.0, y1 + pad * h)
    box = [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]
    flat = []
    for x, y, v in kpts:
        flat += [min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0), v] if v > 0 else [0.0, 0.0, 0]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("0 " + " ".join(f"{b:.6f}" for b in box) + " "
                    + " ".join(f"{a:.6f}" if i % 3 != 2 else str(int(a)) for i, a in enumerate(flat)) + "\n")
