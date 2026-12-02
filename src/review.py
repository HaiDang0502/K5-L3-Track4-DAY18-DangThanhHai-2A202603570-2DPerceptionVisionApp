"""Rà và sửa nhãn 21 điểm bàn tay trong một cửa sổ OpenCV.

    python src/review.py --split test          # rà tập test (bắt buộc 100%)
    python src/review.py --split val
    python src/review.py --split train --todo  # chỉ ảnh chưa rà

Sửa một điểm (chọn một trong ba cách)
    1. Kéo   : giữ chuột trái trên điểm và kéo.
    2. Bấm   : bấm vào điểm để CHỌN (vòng vàng), rồi bấm vào chỗ đúng để đặt điểm tới đó.
    3. Phím  : Tab / ` để chọn điểm sau / trước, rồi i j k l (hoặc mũi tên) để nhích 2 px.
    Chuột phải hoặc phím h: bật/tắt "không thấy" (v=0) cho điểm, ví dụ ngón ra ngoài khung.
Phím
    Space/Enter/y: nhãn đúng (lưu nếu đã sửa) -> ảnh sau
    x            : bỏ ảnh (mờ, không thấy tay, hoặc số ngón khác tên file)
    t            : đặt bàn tay mẫu khi chưa có nhãn, rồi sửa từng điểm
    r            : hoàn tác về nhãn đang lưu
    n / p        : ảnh sau / trước (không đánh dấu)
    q / Esc      : lưu tiến độ và thoát
Thêm --debug để in toạ độ chuột ra terminal nếu chuột không ăn.
"""
import argparse
import csv
import ctypes

import cv2
import numpy as np

from common import (BONES, FRAMES, LABELS, N_KPT, REVIEW, SPLIT, kpt_color,
                    parse_name, read_label, write_label)

WIN = "review"
PICK_RADIUS = 22  # px trên màn hình
FINGERS = ["cai", "tro", "giua", "ap-ut", "ut"]
JOINTS = ["goc", "khop1", "khop2", "dau"]
KPT_NAMES = ["co tay"] + [f"{f} {j}" for f in FINGERS for j in JOINTS]
ARROWS = {2424832: (-1, 0), 2555904: (1, 0), 2490368: (0, -1), 2621440: (0, 1),
          ord("j"): (-1, 0), ord("l"): (1, 0), ord("i"): (0, -1), ord("k"): (0, 1)}


def load_review():
    if not REVIEW.exists():
        return {}
    with open(REVIEW, encoding="utf-8") as f:
        return {r["image"]: r["status"] for r in csv.DictReader(f)}


def save_review(status):
    REVIEW.parent.mkdir(parents=True, exist_ok=True)
    with open(REVIEW, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "status"])
        for k in sorted(status):
            w.writerow([k, status[k]])


def screen_height():
    try:
        return ctypes.windll.user32.GetSystemMetrics(1)
    except Exception:
        return 1080


def template_pixels(w, h):
    """Bàn tay mẫu = trung bình các nhãn đã có, chuẩn hoá theo cổ tay và khớp gốc ngón giữa."""
    shapes = []
    for lp in LABELS.glob("*.txt"):
        k = read_label(lp)
        if not k or any(v == 0 for _, _, v in k):
            continue
        im = cv2.imread(str(FRAMES / (lp.stem + ".jpg")))
        if im is None:
            continue
        ih, iw = im.shape[:2]
        pts = np.array([[x * iw, y * ih] for x, y, _ in k])
        pts -= pts[0]
        s = np.linalg.norm(pts[9])
        if s > 1:
            shapes.append(pts / s)
        if len(shapes) >= 100:
            break
    if not shapes:
        raise SystemExit("Chưa có nhãn nào để làm bàn tay mẫu; chạy src/autolabel.py trước.")
    mean = np.mean(shapes, axis=0) * (0.15 * h)
    mean += np.array([w * 0.5, h * 0.7])
    return [[float(x), float(y), 2] for x, y in mean]


class Editor:
    def __init__(self, items, status, scale, debug=False):
        self.items, self.status, self.scale, self.debug = items, status, scale, debug
        self.i, self.drag, self.sel, self.dirty = 0, None, None, False
        self.template = None
        self.bar_h = 0
        self.load()

    # --- dữ liệu -------------------------------------------------------
    def load(self):
        name = self.items[self.i]
        self.img = cv2.imread(str(FRAMES / name))
        self.h, self.w = self.img.shape[:2]
        k = read_label(LABELS / (name.rsplit(".", 1)[0] + ".txt"))
        # lưu điểm theo pixel; điểm v=0 vẫn giữ toạ độ để có thể đặt lại
        self.kpts = None if k is None else [[x * self.w, y * self.h, v] for x, y, v in k]
        self.dirty, self.sel, self.drag = False, None, None

    def save_label(self):
        name = self.items[self.i]
        lp = LABELS / (name.rsplit(".", 1)[0] + ".txt")
        write_label(lp, [[x / self.w, y / self.h, v] for x, y, v in self.kpts])

    def move(self, j, x, y):
        self.kpts[j][:2] = [min(max(x, 0), self.w - 1), min(max(y, 0), self.h - 1)]
        self.kpts[j][2] = 2
        self.dirty = True

    # --- vẽ ------------------------------------------------------------
    def render(self):
        s = self.scale
        view = cv2.resize(self.img, (int(self.w * s), int(self.h * s)), interpolation=cv2.INTER_AREA)
        if self.kpts:
            for a, b in BONES:
                xa, ya, va = self.kpts[a]
                xb, yb, vb = self.kpts[b]
                if va and vb:
                    cv2.line(view, (int(xa * s), int(ya * s)), (int(xb * s), int(yb * s)), (220, 220, 220), 1, cv2.LINE_AA)
            for j, (x, y, v) in enumerate(self.kpts):
                c = (int(x * s), int(y * s))
                if v:
                    cv2.circle(view, c, 5, kpt_color(j), -1, cv2.LINE_AA)
                    cv2.circle(view, c, 5, (0, 0, 0), 1, cv2.LINE_AA)
                else:
                    cv2.drawMarker(view, c, (128, 128, 128), cv2.MARKER_TILTED_CROSS, 10, 2)
                cv2.putText(view, str(j), (c[0] + 6, c[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
            if self.sel is not None:
                x, y, _ = self.kpts[self.sel]
                cv2.circle(view, (int(x * s), int(y * s)), 11, (0, 255, 255), 2, cv2.LINE_AA)
        name = self.items[self.i]
        scene, count, hand = parse_name(name)
        st = self.status.get(name, "chua ra")
        done = sum(1 for n in self.items if n in self.status)
        sel = "-" if self.sel is None else f"{self.sel} ({KPT_NAMES[self.sel]}{', an' if not self.kpts[self.sel][2] else ''})"
        lines = [f"{self.i + 1}/{len(self.items)}  {name}  [{SPLIT.get(scene, '?')}]  da ra {done}",
                 f"so ngon = {count}  tay = {hand}  trang thai = {st}{'  *DA SUA*' if self.dirty else ''}",
                 f"diem chon: {sel}" + ("   KHONG CO NHAN: bam t" if not self.kpts else ""),
                 "Space=dung  x=bo  Tab=chon diem  ijkl=nhich  h=an/hien  r=hoan tac  q=thoat"]
        bar = np.zeros((20 * len(lines) + 8, view.shape[1], 3), np.uint8)
        for k, t in enumerate(lines):
            cv2.putText(bar, t, (6, 18 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45 if k < 3 else 0.38,
                        (255, 255, 255) if k < 3 else (170, 170, 170), 1, cv2.LINE_AA)
        self.bar_h = bar.shape[0]
        cv2.imshow(WIN, np.vstack([bar, view]))

    # --- chuột ---------------------------------------------------------
    def nearest(self, x, y):
        if not self.kpts:
            return None
        d = [np.hypot(px - x, py - y) if v else np.inf for px, py, v in self.kpts]
        j = int(np.argmin(d))
        return j if d[j] * self.scale <= PICK_RADIUS else None

    def on_mouse(self, ev, mx, my, flags, _):
        x, y = mx / self.scale, (my - self.bar_h) / self.scale
        if self.debug and ev in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONDOWN):
            print(f"chuột ev={ev} màn hình=({mx},{my}) ảnh=({x:.0f},{y:.0f}) gần điểm={self.nearest(x, y)}")
        if not self.kpts or y < 0:
            return
        if ev == cv2.EVENT_LBUTTONDOWN:
            j = self.nearest(x, y)
            if j is not None:          # bấm trúng điểm: chọn và bắt đầu kéo
                self.sel = self.drag = j
            elif self.sel is not None:  # bấm chỗ trống: đặt điểm đang chọn tới đó
                self.move(self.sel, x, y)
            self.render()
        elif ev == cv2.EVENT_MOUSEMOVE and self.drag is not None and flags & cv2.EVENT_FLAG_LBUTTON:
            self.move(self.drag, x, y)
            self.render()
        elif ev == cv2.EVENT_LBUTTONUP:
            self.drag = None
        elif ev == cv2.EVENT_RBUTTONDOWN:
            j = self.nearest(x, y)
            j = self.sel if j is None else j
            if j is not None:
                self.sel = j
                self.kpts[j][2] = 0 if self.kpts[j][2] else 2
                self.dirty = True
                self.render()

    # --- vòng lặp ------------------------------------------------------
    def go(self, step):
        self.i = min(max(self.i + step, 0), len(self.items) - 1)
        self.load()

    def run(self):
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WIN, self.on_mouse)
        while True:
            self.render()
            k = cv2.waitKeyEx(0)
            if k == -1:
                continue
            name = self.items[self.i]
            c = k & 0xFF if k < 256 else None
            if c in (ord("q"), 27):
                break
            if k in ARROWS and self.kpts:
                if self.sel is None:
                    self.sel = 0
                dx, dy = ARROWS[k]
                x, y, _ = self.kpts[self.sel]
                self.move(self.sel, x + 2 * dx / self.scale, y + 2 * dy / self.scale)
            elif c in (9, ord("`")) and self.kpts:   # Tab / `: chọn điểm sau / trước
                step = 1 if c == 9 else -1
                self.sel = (0 if self.sel is None else (self.sel + step)) % N_KPT
            elif c == ord("h") and self.kpts and self.sel is not None:
                self.kpts[self.sel][2] = 0 if self.kpts[self.sel][2] else 2
                self.dirty = True
            elif c in (ord(" "), 13, ord("y")):
                if not self.kpts:
                    print(f"{name}: chưa có nhãn; bấm t để đặt bàn tay mẫu hoặc x để bỏ ảnh")
                    continue
                if sum(v > 0 for *_, v in self.kpts) < 2:
                    print(f"{name}: cần ít nhất 2 điểm thấy được")
                    continue
                if self.dirty:
                    self.save_label()
                self.status[name] = "fixed" if self.dirty or self.status.get(name) == "fixed" else "ok"
                save_review(self.status)
                if self.i == len(self.items) - 1:
                    print("Đã tới ảnh cuối.")
                    self.load()
                else:
                    self.go(1)
            elif c == ord("x"):
                self.status[name] = "drop"
                save_review(self.status)
                self.go(1)
            elif c == ord("t"):
                if self.template is None or self.template[0] != (self.w, self.h):
                    self.template = ((self.w, self.h), template_pixels(self.w, self.h))
                self.kpts = [list(p) for p in self.template[1]]
                self.sel, self.dirty = 0, True
            elif c == ord("r"):
                self.load()
            elif c == ord("n"):
                self.go(1)
            elif c == ord("p"):
                self.go(-1)
        save_review(self.status)
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val", "test", "all"], default="test")
    ap.add_argument("--todo", action="store_true", help="chỉ hiện ảnh chưa rà")
    ap.add_argument("--height", type=int, default=0, help="chiều cao ảnh hiển thị (px); mặc định vừa màn hình")
    ap.add_argument("--debug", action="store_true", help="in toạ độ chuột ra terminal")
    args = ap.parse_args()

    status = load_review()
    items = []
    for p in sorted(FRAMES.glob("*.jpg")):
        scene = parse_name(p.name)[0]
        if args.split != "all" and SPLIT.get(scene) != args.split:
            continue
        if args.todo and p.name in status:
            continue
        items.append(p.name)
    if not items:
        print("Không còn ảnh nào cần rà.")
        return
    h = cv2.imread(str(FRAMES / items[0])).shape[0]
    disp = args.height or min(860, screen_height() - 200)
    print(__doc__)
    print(f"Hiển thị ảnh cao {disp}px. Dùng --height để đổi.")
    Editor(items, status, disp / h, args.debug).run()
    vals = [status.get(n) for n in items]
    print(f"{args.split}: ok={vals.count('ok')} fixed={vals.count('fixed')} drop={vals.count('drop')} "
          f"chưa rà={vals.count(None)}")


if __name__ == "__main__":
    main()
