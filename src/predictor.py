"""Bộ dự đoán dùng chung cho app, web và đánh giá.

Cấu hình đã chốt trên val (models/app_config.json):
  * đếm ngón : YOLO classification fine-tune (models/count_cls.pt)
  * vẽ bàn tay: YOLO pose fine-tune 21 điểm (models/final.pt, conf trong models/conf.txt)
"""
import json
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from fingers import count as rule_count, load_rule

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "models" / "app_config.json"


class HandCounter:
    def __init__(self, method=None):
        cfg = json.loads(CONFIG.read_text(encoding="utf-8")) if CONFIG.exists() else {}
        self.method = method or cfg.get("count_method", "cls")
        self.pose = YOLO(str(ROOT / "models" / "final.pt"))
        self.conf = float((ROOT / "models" / "conf.txt").read_text().strip())
        self.cls = YOLO(str(ROOT / "models" / "count_cls.pt")) if self.method == "cls" else None
        self.rule = load_rule()

    def keypoints(self, img):
        r = self.pose.predict(img, imgsz=320, conf=self.conf, verbose=False)[0]
        if not len(r.boxes):
            return None
        return r.keypoints.xy[int(r.boxes.conf.argmax())].cpu().numpy()

    def count(self, img, kpts=None):
        """Trả về (số ngón, độ tin cậy). Phương pháp pose: -1 nếu không thấy tay."""
        if self.method == "cls":
            r = self.cls.predict(img, imgsz=224, verbose=False)[0]
            return int(r.names[int(r.probs.top1)]), float(r.probs.top1conf)
        if kpts is None:
            return -1, 0.0
        return rule_count(kpts, self.rule), 1.0

    def __call__(self, img):
        k = self.keypoints(img)
        c, p = self.count(img, k)
        return {"count": c, "prob": round(p, 3),
                "kpts": None if k is None else np.round(k, 1).tolist()}
