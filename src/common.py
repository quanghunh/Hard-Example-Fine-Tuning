"""Dùng chung cho mọi script: đường dẫn, cấu hình, lớp, đọc danh sách, IoU, nhãn.

Thư mục gốc (ROOT) = thư mục repo. Trong Docker local là /workspace, trên RunPod là nơi giải nén gói.
Đổi bằng biến môi trường M35_ROOT nếu cần.

Bố cục:
  ROOT/data/bdd100k/...                  dữ liệu gốc (chỉ cần ở PC, cho bước chia tập + chuẩn bị)
  ROOT/data/prepared/images/<split>/<sub>/<ảnh>.jpg      ảnh đã chép (bản chính thức + toàn bộ val)
  ROOT/data/prepared/labels/...           nhãn YOLO các tập được xem nhãn (+ ảnh pool đã mở nhãn)
  ROOT/data/prepared/pool_labels_hidden/  nhãn pool (ẩn), mở dần khi được chọn
  ROOT/data/prepared/meta/                profile.csv + nhãn đầy đủ (kèm che/cắt mép) để chấm
  ROOT/data/prepared/x<S>_<tập>.txt      danh sách ảnh từng tập, đường dẫn "./images/..." (tương đối)
  ROOT/data/prepared/splits/              kết quả chia tập (split/subdir/ảnh)
  ROOT/results/<bản chạy>/               kết quả, bảng, nhật ký
  ROOT/runs/<bản chạy>/                  model

SCALE (S) = 1 là "chay-thu" (quy mô nhỏ trên PC), 10 là "chinh-thuc".
"""
import csv, gzip, json, os, pickle
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(os.environ.get("M35_ROOT") or Path(__file__).resolve().parents[1])
CODE = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(CODE / "configs" / "config.yaml", encoding="utf-8"))
DS = ROOT / "data" / "prepared"
RESULTS = ROOT / "results"
RUNS = ROOT / "runs"
BDD = ROOT / "data" / "bdd100k"

CLASSES = ["pedestrian", "rider", "car", "truck", "bus", "train",
           "motorcycle", "bicycle", "traffic light", "traffic sign"]
NO_AP = {CLASSES.index("train")}          # lớp train quá ít mẫu, bỏ khỏi mAP
W, H = 1280, 720
SETS = ["train", "test", "val", "pool"]
RUN_NAME = {1: "chay-thu", 10: "chinh-thuc"}            # tên thư mục kết quả theo SCALE
RUN_LABEL = {1: "chạy thử", 10: "chạy chính thức"}     # tên hiện trong báo cáo


class Ctx:
    """Mọi đường dẫn phụ thuộc SCALE."""

    def __init__(self, scale=None, variant=None):
        """variant: 'v2' = quy trình đang dùng; '' = bản đầu (v1), chỉ giữ để so sánh. M0 dùng chung giữa các bản."""
        self.scale = int(scale or os.environ.get("M35_SCALE", 1))
        self.variant = variant if variant is not None else os.environ.get("M35_VARIANT", "")
        base = RUN_NAME.get(self.scale, f"x{self.scale}")
        self.label = RUN_LABEL.get(self.scale, f"×{self.scale}")
        suf = base if self.variant == "v2" else f"{base}-{self.variant or 'v1'}"
        self.tag = suf
        self.out = RESULTS / suf
        self.runs = RUNS / suf
        self.m0_runs = RUNS / base
        self.evald = self.out / "eval"
        for d in (self.out, self.runs, self.evald):
            d.mkdir(parents=True, exist_ok=True)

    def size(self, s):
        return CFG["split"]["base_sizes"][s] * self.scale

    def list_file(self, s):
        """s: train/test/val/pool/val_full hoặc tên tập tạm (vd m2_r1_ft). Nằm ngay trong DS để './' đúng."""
        if s == "val_full":
            return DS / "val_full.txt"
        if s in SETS:
            return DS / f"x{self.scale}_{s}.txt"
        return DS / f"{self.tag}_{s}.txt"        # danh sách tạm theo bản chạy (vd chay-thu_m2_r1_ft)

    def names(self, s):
        return [name_of(l) for l in read_list(self.list_file(s))]

    def gt(self, s):
        """Nhãn đầy đủ của tập s ở SCALE hiện tại (tập con của bản chính thức đã lưu)."""
        return subset_gt(load_gt(s), self.names(s))

    def m0(self):
        return self.m0_runs / "m0" / "weights" / "best.pt"

    def weights(self, branch, r):
        return self.m0() if r == 0 else self.runs / f"{branch}_r{r}" / "weights" / "best.pt"

    def log(self, msg):
        print(msg, flush=True)
        with open(self.out / "NHAT_KY.md", "a", encoding="utf-8") as f:
            f.write(msg + "\n")


# ------------------------------------------------------------------ tiện ích
def read_list(p):
    return [l.strip() for l in open(p, encoding="utf-8") if l.strip()]


def write_list(p, items):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text("\n".join(items) + "\n", encoding="utf-8")


def rel_of(line):
    """'./images/train/train_001/x.jpg' -> 'train/train_001/x.jpg'"""
    return line.replace("\\", "/").split("images/", 1)[1]


def name_of(line):
    return line.replace("\\", "/").rsplit("/", 1)[-1]


def abs_path(line):
    return str(DS / "images" / rel_of(line))


def save_pkl(obj, f):
    Path(f).parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(obj, gzip.open(f, "wb"))


def load_pkl(f):
    return pickle.load(gzip.open(f, "rb"))


def iou_mat(a, b):
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def profile():
    """name -> dict(timeofday, weather, scene, ...) cho mọi ảnh trong gói."""
    f = DS / "meta" / "profile.csv"
    return {r["image"]: r for r in csv.DictReader(open(f, encoding="utf-8"))}


def tod_group(t):
    return {"night": "Đêm", "dawn/dusk": "Bình minh/hoàng hôn"}.get(t, "Ngày")


def wx_group(w):
    return "tốt" if w in ("clear", "partly cloudy", "overcast") else ("xấu" if w in ("rainy", "snowy", "foggy") else "không rõ")


def dens_group(n):
    return "thưa" if n <= 10 else ("vừa" if n <= 25 else "đông")


def hard_condition(row):
    """Điều kiện khó cho lỗi L6: đêm hoặc thời tiết xấu (thẻ cấp ảnh, có sẵn kể cả với ảnh pool)."""
    return row["timeofday"] == "night" or wx_group(row["weather"]) == "xấu"


def load_gt(set_name):
    """Nhãn đầy đủ của một tập (đã lưu ở bước chuẩn bị): names, img, cls, xyxy, occ, trunc."""
    hidden = set_name == "pool"
    f = (DS / "pool_labels_hidden" if hidden else DS / "meta") / f"gt_{set_name}.pkl.gz"
    return load_pkl(f)


def subset_gt(gt, names):
    """Lấy nhãn của một tập con ảnh (giữ thứ tự names)."""
    pos = {n: i for i, n in enumerate(gt["names"])}
    idx = np.array([pos[n] for n in names])
    newi = np.full(len(gt["names"]), -1); newi[idx] = np.arange(len(idx))
    m = newi[gt["img"]] >= 0
    out = {k: gt[k][m] for k in ("cls", "xyxy", "occ", "trunc")}
    out["img"] = newi[gt["img"][m]].astype(np.int32)
    out["names"] = list(names)
    return out


def yaml_data(path, train_list, val_list):
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(f"train: {Path(train_list).as_posix()}\nval: {Path(val_list).as_posix()}\n"
                          f"nc: {len(CLASSES)}\nnames:\n{names}\n", encoding="utf-8")
    return path


def pct(x, d=1):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{d}f}"


def fmt(n):
    return f"{n:,}".replace(",", ".")


def dump_json(obj, f):
    Path(f).write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
