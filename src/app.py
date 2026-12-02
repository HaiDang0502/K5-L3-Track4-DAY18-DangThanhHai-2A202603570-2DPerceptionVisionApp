"""App "Bé học đếm": trả lời phép tính bằng số ngón tay.

YOLO classification (fine-tune) đếm ngón, YOLO pose (fine-tune) vẽ 21 điểm -> chỉ chốt khi N frame liền nhau cùng một số.

    python src/app.py                                  # webcam, chế độ đố
    python src/app.py --mode count                     # webcam, chỉ đếm
    python src/app.py --source a.mp4 b.mp4 --questions 1+2 2+2 --save docs/demo.gif --no-show

Phím: q thoát, n bỏ qua câu hỏi.
"""
import argparse
import random
from collections import deque
from pathlib import Path

import cv2

from common import BONES, kpt_color
from predictor import HandCounter

ROOT = Path(__file__).resolve().parents[1]


class Stabilizer:
    """Chỉ trả về số ngón khi N frame gần nhất giống nhau; tránh kết quả chớp theo frame."""

    def __init__(self, n):
        self.buf = deque(maxlen=n)

    def update(self, c):
        self.buf.append(c)
        if len(self.buf) == self.buf.maxlen and len(set(self.buf)) == 1 and c >= 0:
            return c
        return None


class Quiz:
    def __init__(self, questions=None, seed=0):
        self.fixed = list(questions or [])
        self.rng = random.Random(seed)
        self.score = self.total = 0
        self.feedback, self.fb_frames = "", 0
        self.next()

    def next(self):
        if self.fixed:
            a, b = map(int, self.fixed.pop(0).split("+"))
        else:
            ans = self.rng.randint(0, 5)
            a = self.rng.randint(0, ans)
            b = ans - a
        self.a, self.b, self.answer = a, b, a + b

    def check(self, c, hold):
        """c: số ngón đã ổn định. Trả lời đúng -> câu mới."""
        if self.fb_frames > 0:
            self.fb_frames -= 1
            return
        if c is None:
            return
        if c == self.answer:
            self.score += 1
            self.total += 1
            self.feedback, self.fb_frames = f"DUNG! {self.a}+{self.b}={c}", hold * 2
            self.next()
        else:
            self.feedback, self.fb_frames = f"Chua dung ({c}), thu lai nhe", hold


def draw_hand(img, k):
    P = [(int(x), int(y)) for x, y in k[:, :2]]
    for a, b in BONES:
        cv2.line(img, P[a], P[b], (230, 230, 230), 2, cv2.LINE_AA)
    for j, p in enumerate(P):
        cv2.circle(img, p, 5, kpt_color(j), -1, cv2.LINE_AA)


def panel(img, lines, color=(255, 255, 255)):
    k = min(1.0, img.shape[1] / 480)  # co chữ theo chiều rộng khung
    lh = int(34 * k)
    h = lh * len(lines) + 10
    over = img.copy()
    cv2.rectangle(over, (0, 0), (img.shape[1], h), (0, 0, 0), -1)
    cv2.addWeighted(over, 0.6, img, 0.4, 0, img)
    for i, (t, c) in enumerate(lines):
        cv2.putText(img, t, (8, int(26 * k) + 4 + lh * i), cv2.FONT_HERSHEY_SIMPLEX, 0.85 * k, c or color,
                    max(1, round(2 * k)), cv2.LINE_AA)


def frames(sources):
    for s in sources:
        cap = cv2.VideoCapture(int(s) if s.isdigit() else s)
        ok, f = cap.read()
        while ok:
            yield f
            ok, f = cap.read()
        cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", nargs="+", default=["0"], help="0 = webcam, hoặc các file video")
    ap.add_argument("--mode", choices=["quiz", "count"], default="quiz")
    ap.add_argument("--questions", nargs="*", help="câu hỏi cố định, ví dụ 1+2 0+4")
    ap.add_argument("--hold", type=int, default=8, help="số frame liền nhau để chốt câu trả lời")
    ap.add_argument("--save", help="lưu kết quả: .mp4 hoặc .gif")
    ap.add_argument("--width", type=int, default=480, help="chiều rộng khung hiển thị/lưu")
    ap.add_argument("--gif-step", type=int, default=3, help="lấy 1 frame mỗi N frame khi lưu GIF")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    counter = HandCounter()
    stab = Stabilizer(args.hold)
    quiz = Quiz(args.questions) if args.mode == "quiz" else None
    writer, gif = None, []

    for i, frame in enumerate(frames(args.source)):
        if args.source == ["0"]:
            frame = cv2.flip(frame, 1)  # như soi gương
        k = counter.keypoints(frame)
        raw, prob = counter.count(frame, k)
        if k is not None:
            draw_hand(frame, k)
        stable = stab.update(raw)

        s = args.width / frame.shape[1]
        view = cv2.resize(frame, (args.width, int(frame.shape[0] * s)))
        shown = "?" if stable is None else str(stable)
        lines = []
        if quiz:
            quiz.check(stable, args.hold)
            lines.append((f"{quiz.a} + {quiz.b} = ?   diem: {quiz.score}", (0, 255, 255)))
        lines.append((f"so ngon: {shown}   (frame: {'-' if raw < 0 else raw})", None))
        if quiz and quiz.fb_frames > 0:
            lines.append((quiz.feedback, (0, 255, 0) if quiz.feedback.startswith("DUNG") else (0, 140, 255)))
        panel(view, lines)

        if args.save:
            if args.save.endswith(".gif"):
                if i % args.gif_step == 0:
                    gif.append(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
            else:
                if writer is None:
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 30, view.shape[1::-1])
                writer.write(view)
        if not args.no_show:
            cv2.imshow("Be hoc dem", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("n") and quiz:
                quiz.next()
    if writer:
        writer.release()
    if gif:
        from PIL import Image
        ims = [Image.fromarray(g) for g in gif]
        ims[0].save(args.save, save_all=True, append_images=ims[1:], duration=33 * args.gif_step, loop=0, optimize=True)
    if args.save:
        print(f"Đã lưu {args.save}")
    if quiz:
        print(f"Trả lời đúng {quiz.score} câu")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
