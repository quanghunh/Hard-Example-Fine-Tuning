"""Cấu hình chung cho bộ kiểm thử.

- Đặt M35_ROOT trỏ tới một thư mục tạm TRƯỚC khi import code pipeline, vì common.py đọc ROOT lúc import.
  Nhờ vậy test không bao giờ đọc/ghi vào data/, runs/ hay results/ thật.
- Thêm src vào sys.path để import thẳng các module.
- Thay ultralytics và cv2 bằng module giả: test nào lỡ gọi tới model hay đọc ảnh sẽ báo lỗi ngay,
  bảo đảm bộ test chạy được trên máy không có GPU và không có dataset.
"""
import csv
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pytest

TMP_ROOT = Path(tempfile.mkdtemp(prefix="m35_test_root_"))
os.environ["M35_ROOT"] = str(TMP_ROOT)
os.environ.pop("M35_SCALE", None)
os.environ.pop("M35_VARIANT", None)

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "src"
sys.path.insert(0, str(SCRIPTS))


def _no_gpu(*a, **k):
    raise RuntimeError("Bộ test không được gọi model YOLO hay đọc ảnh thật")


for _name, _attr in (("ultralytics", "YOLO"), ("cv2", "imread")):
    if _name not in sys.modules:
        _m = types.ModuleType(_name)
        setattr(_m, _attr, _no_gpu)
        sys.modules[_name] = _m

PROFILE_COLS = ["image", "split", "subdir", "weather", "timeofday", "scene", "n_boxes", "n_small", "n_tiny",
                "n_occluded", "n_truncated", "n_pedestrian", "n_rider", "n_car", "n_truck", "n_bus", "n_train",
                "n_motorcycle", "n_bicycle", "n_traffic_light", "n_traffic_sign"]


def profile_row(image, timeofday="daytime", weather="clear", scene="city street", n_boxes=15, split="train",
                subdir="train_000", **counts):
    row = {c: 0 for c in PROFILE_COLS}
    row.update(image=image, split=split, subdir=subdir, weather=weather, timeofday=timeofday, scene=scene,
               n_boxes=n_boxes)
    row.update(counts)
    return row


@pytest.fixture
def root():
    """Thư mục gốc tạm (M35_ROOT) mà mọi module pipeline đang dùng."""
    return TMP_ROOT


@pytest.fixture
def write_profile():
    """Ghi data/prepared/meta/profile.csv (thẻ cấp ảnh) cho các ảnh giả của một test."""
    from common import DS

    def _write(rows):
        f = DS / "meta" / "profile.csv"
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "w", encoding="utf-8", newline="") as fo:
            w = csv.DictWriter(fo, fieldnames=PROFILE_COLS)
            w.writeheader()
            for r in rows:
                w.writerow(r if isinstance(r, dict) else profile_row(r))
        return f

    return _write


def make_gt(names, objs):
    """objs: list (img, cls, x1, y1, x2, y2[, occ[, trunc]]) -> dict nhãn đúng định dạng prepare.py ghi ra."""
    img, cls, xyxy, occ, trunc = [], [], [], [], []
    for o in objs:
        img.append(o[0]); cls.append(o[1]); xyxy.append(o[2:6])
        occ.append(bool(o[6]) if len(o) > 6 else False)
        trunc.append(bool(o[7]) if len(o) > 7 else False)
    return {"names": list(names), "img": np.array(img, np.int32), "cls": np.array(cls, np.int16),
            "xyxy": np.array(xyxy, np.float32).reshape(-1, 4), "occ": np.array(occ, bool),
            "trunc": np.array(trunc, bool)}


def make_pred(names, boxes):
    """boxes: list (img, cls, conf, x1, y1, x2, y2) -> dict dự đoán đúng định dạng evaluate.predict."""
    img, cls, conf, xyxy = [], [], [], []
    for b in boxes:
        img.append(b[0]); cls.append(b[1]); conf.append(b[2]); xyxy.append(b[3:7])
    return {"names": list(names), "img": np.array(img, np.int32), "cls": np.array(cls, np.int16),
            "conf": np.array(conf, np.float32), "xyxy": np.array(xyxy, np.float32).reshape(-1, 4)}


@pytest.fixture
def gt_factory():
    return make_gt


@pytest.fixture
def pred_factory():
    return make_pred


def pytest_sessionfinish(session, exitstatus):
    """Xoá thư mục gốc tạm sau khi chạy xong."""
    import shutil
    shutil.rmtree(TMP_ROOT, ignore_errors=True)
