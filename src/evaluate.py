"""Chọn cấu hình trên val và đo một lần trên test.

    python src/evaluate.py select   # dò ngưỡng conf của YOLO và min_detection_confidence của
                                    # MediaPipe trên VAL -> models/conf.txt, models/baseline_mp.json
    python src/evaluate.py test     # đo cấu hình đã chốt trên TEST -> docs/test-metrics.txt, docs/errors/

Chỉ số của app: độ chính xác đếm ngón (0-5) trên từng ảnh; không thấy tay = sai.
Phương án đếm của app được chọn trên val giữa: YOLO pose + luật đếm, YOLO classification.
Chỉ số của model: pose mAP50 / mAP50-95 (OKS) từ Ultralytics.
"""
import argparse
import collections
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from common import BONES, DATASET, kpt_color
from fingers import count, load_rule

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "final.pt"
CONF = ROOT / "models" / "conf.txt"
MP_CFG = ROOT / "models" / "baseline_mp.json"
CLS = ROOT / "models" / "count_cls.pt"
APP_CFG = ROOT / "models" / "app_config.json"
DOCS = ROOT / "docs"
IMGSZ = 320


def items(split):
    with open(DATASET / "meta.csv", encoding="utf-8") as f:
        return [(DATASET / "images" / split / r["image"], int(r["count"]))
                for r in csv.DictReader(f) if r["split"] == split]


# ---------- hai cách lấy 21 điểm ------------------------------------------
def yolo_kpts(model, paths, conf):
    out = []
    for i in range(0, len(paths), 16):
        for res in model.predict([str(p) for p in paths[i:i + 16]], imgsz=IMGSZ, conf=conf, verbose=False):
            if len(res.boxes) == 0:
                out.append(None)
            else:
                j = int(res.boxes.conf.argmax())
                out.append(res.keypoints.xy[j].cpu().numpy())
    return out


def mp_kpts(paths, min_conf):
    import mediapipe as mp
    out = []
    with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1,
                                  model_complexity=1, min_detection_confidence=min_conf) as hands:
        for p in paths:
            img = cv2.imread(str(p))
            h, w = img.shape[:2]
            res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            out.append(None if not res.multi_hand_landmarks else
                       np.array([[lm.x * w, lm.y * h] for lm in res.multi_hand_landmarks[0].landmark]))
    return out


def cls_pred(paths):
    from ultralytics import YOLO
    m = YOLO(str(CLS))
    out = []
    for i in range(0, len(paths), 32):
        for r in m.predict([str(p) for p in paths[i:i + 32]], imgsz=224, verbose=False):
            out.append(int(r.names[int(r.probs.top1)]))
    return out


def acc_of(pred, truth):
    return float(np.mean([p == t for p, t in zip(pred, truth)]))


def count_acc(kpts, truth, rule):
    pred = [-1 if k is None else count(k, rule) for k in kpts]
    acc = float(np.mean([p == t for p, t in zip(pred, truth)]))
    return acc, pred


# ---------- chọn trên val ---------------------------------------------------
def select():
    from ultralytics import YOLO
    rule = load_rule()
    data = items("val")
    paths, truth = [p for p, _ in data], [t for _, t in data]
    model = YOLO(str(MODEL))
    lines = ["# Chọn cấu hình trên VAL (count accuracy)"]
    best = (-1, None)
    for c in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        acc, pred = count_acc(yolo_kpts(model, paths, c), truth, rule)
        miss = pred.count(-1)
        lines.append(f"yolo conf={c:<4}  acc={acc:.3f}  khong thay tay={miss}")
        if acc > best[0] + 1e-9:
            best = (acc, c)
    CONF.write_text(f"{best[1]}\n")
    mbest = (-1, None)
    for c in (0.1, 0.3, 0.5, 0.7):
        acc, pred = count_acc(mp_kpts(paths, c), truth, rule)
        lines.append(f"mediapipe min_detection_confidence={c:<4}  acc={acc:.3f}  khong thay tay={pred.count(-1)}")
        if acc > mbest[0] + 1e-9:
            mbest = (acc, c)
    MP_CFG.write_text(json.dumps({"min_detection_confidence": mbest[1], "model_complexity": 1}, indent=2))
    cacc = acc_of(cls_pred(paths), truth)
    lines.append(f"yolo classification (count_cls.pt)  acc={cacc:.3f}")
    method = "cls" if cacc > best[0] else "pose"
    APP_CFG.write_text(json.dumps({
        "count_method": method, "chosen_on": f"val ({len(paths)} ảnh)",
        "val_count_accuracy": {"cls": round(cacc, 3), f"pose+rule conf={best[1]}": round(best[0], 3),
                               f"baseline mediapipe+rule min_det={mbest[1]}": round(mbest[0], 3)}},
        ensure_ascii=False, indent=2), encoding="utf-8")
    lines.append(f"CHỐT: phương án đếm của app = {method}; yolo pose conf={best[1]} (val acc {best[0]:.3f}); "
                 f"cls val acc {cacc:.3f}; baseline mediapipe min_detection_confidence={mbest[1]} (val acc {mbest[0]:.3f})")
    (DOCS / "val-selection.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# ---------- đo test ----------------------------------------------------------
def draw(path, k, truth, pred, out):
    img = cv2.imread(str(path))
    if k is not None:
        P = [(int(x), int(y)) for x, y in k[:, :2]]
        for a, b in BONES:
            cv2.line(img, P[a], P[b], (230, 230, 230), 2, cv2.LINE_AA)
        for j, p in enumerate(P):
            cv2.circle(img, p, 4, kpt_color(j), -1, cv2.LINE_AA)
    txt = f"that {truth} / doan {'khong thay tay' if pred < 0 else pred}"
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(img, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(out), img)
    return img


def confusion(truth, pred):
    labels = list(range(6)) + [-1]
    m = collections.Counter(zip(truth, pred))
    rows = ["that\\doan " + " ".join(f"{('-' if l < 0 else l):>3}" for l in labels)]
    for t in range(6):
        rows.append(f"{t:>10} " + " ".join(f"{m[(t, p)]:>3}" for p in labels))
    return rows


def test(split="test", out=None):
    """split khác test chỉ để thử code (ví dụ val); kết quả ghi vào out."""
    out = Path(out) if out else DOCS
    from ultralytics import YOLO
    rule = load_rule()
    conf = float(CONF.read_text().strip())
    mp_cfg = json.loads(MP_CFG.read_text())
    data = items(split)
    paths, truth = [p for p, _ in data], [t for _, t in data]

    model = YOLO(str(MODEL))
    m = model.val(data=str(DATASET / "data.yaml"), split=split, imgsz=IMGSZ, workers=0, verbose=False,
                  project=str(ROOT / "runs"), name=f"eval-{split}", exist_ok=True)
    ykp = yolo_kpts(model, paths, conf)
    yacc, ypred = count_acc(ykp, truth, rule)
    method = json.loads(APP_CFG.read_text(encoding="utf-8"))["count_method"]
    cpred = cls_pred(paths)
    cacc = acc_of(cpred, truth)
    apred, aacc = (cpred, cacc) if method == "cls" else (ypred, yacc)
    macc, mpred = count_acc(mp_kpts(paths, mp_cfg["min_detection_confidence"]), truth, rule)

    # giới hạn của luật: đếm từ nhãn tay đã rà
    from common import read_label
    gk = []
    for p in paths:
        h, w = cv2.imread(str(p)).shape[:2]
        k = read_label(DATASET / "labels" / split / (p.stem + ".txt"))
        gk.append(np.array([[x * w, y * h] for x, y, _ in k]))
    gacc, _ = count_acc(gk, truth, rule)

    lines = [
        f"# Đo một lần trên {split.upper()}: {len(paths)} ảnh, model {MODEL.name}, imgsz={IMGSZ}",
        f"Kết quả test: Accuracy đếm ngón = {aacc:.3f} (phương án của app đã chốt trên val: {method})",
        f"  YOLO classification fine-tune: Accuracy đếm ngón = {cacc:.3f}",
        f"  YOLO pose fine-tune + luật đếm (conf={conf}): Accuracy đếm ngón = {yacc:.3f}",
        f"Kết quả test: pose mAP50 = {m.pose.map50:.3f}, pose mAP50-95 = {m.pose.map:.3f}, box mAP50 = {m.box.map50:.3f}",
        f"Baseline zero-shot MediaPipe Hands (min_detection_confidence={mp_cfg['min_detection_confidence']}): "
        f"Accuracy đếm ngón = {macc:.3f}",
        f"Trần của luật đếm (dùng nhãn 21 điểm đã rà tay): Accuracy = {gacc:.3f}",
        f"Luật đếm: {json.dumps(rule, ensure_ascii=False)}",
        f"Số ảnh YOLO không thấy tay: {ypred.count(-1)}; MediaPipe không thấy tay: {mpred.count(-1)}",
        "", f"Ma trận nhầm lẫn phương án app ({method}):", *confusion(truth, apred),
        "", "Ma trận nhầm lẫn YOLO pose + luật (cột '-' = không thấy tay):", *confusion(truth, ypred),
        "", "Ma trận nhầm lẫn MediaPipe:", *confusion(truth, mpred),
    ]

    err_dir = out / "errors"
    err_dir.mkdir(parents=True, exist_ok=True)
    for f in err_dir.glob("*.jpg"):
        f.unlink()
    errs = [(p, k, t, pr) for p, k, t, pr in zip(paths, ykp, truth, apred) if pr != t]
    lines += ["", f"Ảnh sai của phương án app ({method}, {len(errs)} ảnh; khung tay vẽ từ YOLO pose):"]
    tiles = []
    for p, k, t, pr in errs:
        img = draw(p, k, t, pr, err_dir / p.name)
        lines.append(f"  {p.name}: that {t}, doan {pr}")
        tiles.append(cv2.resize(img, (180, 320)))
    if tiles:
        while len(tiles) % 6:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
        cv2.imwrite(str(err_dir / "_sheet.jpg"), sheet)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{split}-metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def test_all():
    """Đo thêm trên MỌI frame của bối cảnh test (gồm ảnh bị bỏ vì không gán được 21 điểm).
    Đếm ngón chỉ cần nhãn số ngón từ tên video, nên vẫn đo được. Cấu hình giữ nguyên."""
    from ultralytics import YOLO
    from common import FRAMES, SPLIT, parse_name
    rule = load_rule()
    conf = float(CONF.read_text().strip())
    mp_cfg = json.loads(MP_CFG.read_text())
    paths = [p for p in sorted(FRAMES.glob("*.jpg")) if SPLIT[parse_name(p.name)[0]] == "test"]
    truth = [parse_name(p.name)[1] for p in paths]
    cacc = acc_of(cls_pred(paths), truth)
    yacc, _ = count_acc(yolo_kpts(YOLO(str(MODEL)), paths, conf), truth, rule)
    macc, mpred = count_acc(mp_kpts(paths, mp_cfg["min_detection_confidence"]), truth, rule)
    lines = ["", f"# Đo thêm trên TẤT CẢ {len(paths)} frame của bối cảnh test (gồm ảnh bị bỏ khi rà nhãn), cấu hình giữ nguyên",
             f"Test đầy đủ: Accuracy đếm ngón: cls = {cacc:.3f}; pose + luật = {yacc:.3f}; "
             f"MediaPipe + luật = {macc:.3f} (MediaPipe không thấy tay {mpred.count(-1)} ảnh)"]
    with open(DOCS / "test-metrics.txt", "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["select", "test", "test-all"])
    ap.add_argument("--model", help="mặc định models/final.pt")
    ap.add_argument("--dry-split", help="chỉ để thử code: chạy bước test trên split này (vd val)")
    ap.add_argument("--out", help="thư mục ghi kết quả khi dùng --dry-split")
    args = ap.parse_args()
    if args.model:
        MODEL = Path(args.model)
    if args.step == "select":
        select()
    elif args.step == "test-all":
        test_all()
    else:
        test(args.dry_split or "test", args.out)
