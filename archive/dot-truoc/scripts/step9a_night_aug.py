"""Bước 9a: augmentation "giả ban đêm" (image augment station).

Hai lần train tiếp từ Targeted r3, cùng 4.500 ảnh, cùng tham số, chỉ khác một điểm:
  ctrl      : không giả lập đêm (đối chứng: đo tác dụng của việc chỉ train thêm)
  night_aug : mỗi ảnh KHÔNG phải ảnh đêm có xác suất 50% bị biến thành "giả đêm"
              (giảm sáng theo gamma, ngả xanh, nhiễu cảm biến, vệt lóa đèn)
Sau đó chạy dự đoán trên test cho cả hai.

    python scripts\\step9a_night_aug.py            (cả hai, ~35 phút)
    python scripts\\step9a_night_aug.py --preview  (chỉ lưu ảnh minh họa, vài giây)
"""
import argparse, csv, sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))
ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "configs" / "config.yaml", encoding="utf-8"))
START = ROOT / "runs" / "al" / "targeted_r3" / "weights" / "best.pt"
DATA = ROOT / "data" / "prepared" / "al" / "targeted" / "r3" / "data.yaml"
RUNS = ROOT / "runs" / "step9"
PROFILE = ROOT / "results" / "profile.csv"
P_NIGHT = 0.5
EPOCHS = 8


def night_of():
    return {r["image"]: r["timeofday"] == "night" for r in csv.DictReader(open(PROFILE, encoding="utf-8"))}


def make_night(img, g):
    """img: (3,H,W) float 0–1 RGB trên GPU/CPU. Trả về ảnh giả ban đêm."""
    _, h, w = img.shape
    dev = img.device
    gamma = 1.8 + 1.4 * torch.rand(1, generator=g).item()          # tối đi
    scale = 0.35 + 0.30 * torch.rand(1, generator=g).item()
    out = img.clamp(0, 1) ** gamma * scale
    tint = torch.tensor([0.85, 0.95, 1.12], device=dev).view(3, 1, 1)   # ngả xanh như ảnh đêm
    out = out * tint
    n_lights = int(torch.randint(2, 9, (1,), generator=g).item())  # vệt lóa đèn đường / đèn xe
    if n_lights:
        yy = torch.arange(h, device=dev).view(h, 1).float()
        xx = torch.arange(w, device=dev).view(1, w).float()
        glow = torch.zeros(h, w, device=dev)
        for _ in range(n_lights):
            cy = torch.rand(1, generator=g).item() * h * 0.7          # đèn thường ở nửa trên–giữa ảnh
            cx = torch.rand(1, generator=g).item() * w
            r = 6 + 30 * torch.rand(1, generator=g).item()
            glow += (0.5 + 0.5 * torch.rand(1, generator=g).item()) * torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r))
        out = out + glow.clamp(0, 1).unsqueeze(0) * torch.tensor([1.0, 0.9, 0.7], device=dev).view(3, 1, 1)
    sigma = 0.01 + 0.03 * torch.rand(1, generator=g).item()        # nhiễu cảm biến
    noise = torch.randn(img.shape, generator=g).to(dev) * sigma
    return (out + noise).clamp(0, 1)


def build_trainer():
    from ultralytics.models.yolo.detect import DetectionTrainer
    night = night_of()

    class NightTrainer(DetectionTrainer):
        _g = torch.Generator().manual_seed(CFG["seed"])

        def preprocess_batch(self, batch):
            batch = super().preprocess_batch(batch)
            imgs = batch["img"]                     # (B,3,H,W) float 0–1
            for i, f in enumerate(batch["im_file"]):
                name = f.replace("\\", "/").rsplit("/", 1)[-1]
                if not night.get(name, False) and torch.rand(1, generator=self._g).item() < P_NIGHT:
                    imgs[i] = make_night(imgs[i].float(), self._g).to(imgs.dtype)
            batch["img"] = imgs
            return batch

    return NightTrainer


def train(name, trainer_cls):
    run = RUNS / name
    if (run / "DONE").exists():
        print(name, "đã xong, bỏ qua")
        return run
    from ultralytics import YOLO
    rt = CFG["active_learning"]["round_train"]
    kw = dict(data=str(DATA), project=str(RUNS), name=name, exist_ok=True, imgsz=CFG["model"]["imgsz"],
              batch=CFG["model"]["batch"], epochs=EPOCHS, optimizer=CFG["model"]["optimizer"], lr0=rt["lr0"],
              lrf=rt["lrf"], warmup_epochs=rt["warmup_epochs"], cos_lr=True, close_mosaic=rt["close_mosaic"],
              patience=EPOCHS, amp=True, seed=CFG["seed"], deterministic=True, workers=4, cache=False,
              plots=True, verbose=False)
    model = YOLO(str(START))
    if trainer_cls is None:
        model.train(**kw)
    else:
        model.train(trainer=trainer_cls, **kw)
    (run / "DONE").write_text("ok", encoding="utf-8")
    return run


def preview():
    import cv2
    lst = [l.strip() for l in open(ROOT / "data" / "prepared" / "lists" / "test.txt", encoding="utf-8") if l.strip()]
    night = night_of()
    day = [p for p in lst if not night.get(p.replace("\\", "/").rsplit("/", 1)[-1], True)][:4]
    g = torch.Generator().manual_seed(1)
    rows = []
    for p in day:
        im = cv2.imread(p)[:, :, ::-1].copy()
        t = torch.from_numpy(im).permute(2, 0, 1).float() / 255
        n = (make_night(t, g).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        rows.append(np.concatenate([im, n], 1))
    grid = np.concatenate(rows, 0)[:, :, ::-1]
    grid = cv2.resize(grid, (grid.shape[1] // 2, grid.shape[0] // 2))
    RUNS.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(RUNS / "night_preview.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("Đã lưu", RUNS / "night_preview.jpg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    a = ap.parse_args()
    preview()
    if a.preview:
        return
    import eval_slices as E
    for name, cls in (("ctrl", None), ("night_aug", build_trainer())):
        run = train(name, cls)
        if not (E.OUT / f"pred_s9_{name}_test.pkl.gz").exists():
            E.cmd_predict(argparse.Namespace(weights=str(run / "weights" / "best.pt"), name=f"s9_{name}",
                                             set="test", imgsz=CFG["model"]["imgsz"], batch=16, chunk=64))
    print("XONG 9a")


if __name__ == "__main__":
    main()
