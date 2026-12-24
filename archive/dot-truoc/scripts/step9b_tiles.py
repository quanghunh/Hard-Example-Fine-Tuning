"""Bước 9b: dự đoán theo ô (gần với SAHI) cho vật nhỏ, không train lại.

Mỗi ảnh 1280×720: 1 lần dự đoán trên ảnh đầy đủ + 4 ô 768×432 (2×2, chồng nhau 256 px ngang, 144 px dọc),
mỗi ô phóng lên 960 px (vật to hơn ~1,25 lần so với khi dự đoán cả ảnh ở 960 px). Ghép các hộp, bỏ hộp
của ô bị cắt ở mép trong ô, rồi NMS theo lớp. Lưu dự đoán cùng định dạng eval_slices.py.

    python scripts\\step9b_tiles.py                (Targeted r3, tập test, ~5–8 phút)
"""
import argparse, gzip, pickle, sys, time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import eval_slices as E

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "configs" / "config.yaml", encoding="utf-8"))
W, H = 1280, 720
TW, TH = 768, 432
TILES = [(x, y) for y in (0, H - TH) for x in (0, W - TW)]
EDGE = 4   # px: hộp chạm mép TRONG của ô coi là bị cắt → bỏ (ô khác hoặc ảnh đầy đủ sẽ có hộp nguyên)


def merge(full, tiles, iou=0.6, max_det=300):
    from torchvision.ops import batched_nms
    parts = [full]
    for (x0, y0), b in zip(TILES, tiles):
        if len(b) == 0:
            continue
        b = b.copy()
        keep = np.ones(len(b), bool)
        if x0 > 0: keep &= b[:, 0] > EDGE
        if x0 + TW < W: keep &= b[:, 2] < TW - EDGE
        if y0 > 0: keep &= b[:, 1] > EDGE
        if y0 + TH < H: keep &= b[:, 3] < TH - EDGE
        b = b[keep]
        b[:, [0, 2]] += x0
        b[:, [1, 3]] += y0
        parts.append(b)
    a = np.concatenate(parts) if parts else np.zeros((0, 6), np.float32)
    if len(a) == 0:
        return a
    t = torch.from_numpy(a)
    k = batched_nms(t[:, :4], t[:, 4], t[:, 5].long(), iou)[:max_det]
    return a[k.numpy()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "runs" / "al" / "targeted_r3" / "weights" / "best.pt"))
    ap.add_argument("--name", default="s9_tiles")
    ap.add_argument("--set", default="test")
    ap.add_argument("--batch", type=int, default=20)
    a = ap.parse_args()
    import cv2
    from ultralytics import YOLO
    model = YOLO(a.weights)
    paths, names = E.set_images(a.set)
    P = {"img": [], "cls": [], "conf": [], "xyxy": []}
    t0 = time.time()
    step = 8
    for s in range(0, len(paths), step):
        ims = [cv2.imread(p) for p in paths[s:s + step]]
        crops = []
        for im in ims:
            crops.append(im)
            crops += [np.ascontiguousarray(im[y:y + TH, x:x + TW]) for x, y in TILES]
        res = model.predict(crops, imgsz=CFG["model"]["imgsz"], conf=0.001, iou=0.7, max_det=300,
                            half=True, batch=a.batch, verbose=False)
        for k in range(len(ims)):
            r = res[k * 5:(k + 1) * 5]
            arr = [x.boxes.data.cpu().numpy()[:, :6].astype(np.float32) for x in r]
            m = merge(arr[0], arr[1:])
            P["img"].append(np.full(len(m), s + k, np.int32))
            P["xyxy"].append(m[:, :4]); P["conf"].append(m[:, 4]); P["cls"].append(m[:, 5].astype(np.int16))
        done = min(s + step, len(paths))
        print(f"\r  {done}/{len(paths)} ảnh · {done / (time.time() - t0):.1f} ảnh/s", end="", flush=True)
    print()
    P = {k: np.concatenate(v) for k, v in P.items()}
    P["names"], P["weights"] = names, a.weights
    E.OUT.mkdir(parents=True, exist_ok=True)
    f = E.OUT / f"pred_{a.name}_{a.set}.pkl.gz"
    pickle.dump(P, gzip.open(f, "wb"))
    print("Đã lưu", f, f"({len(P['img'])} hộp, {(time.time() - t0) / 60:.1f} phút)")


if __name__ == "__main__":
    main()
