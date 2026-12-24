"""Bước 5: train M0 (YOLO11n, 960 px) trên base 3.000 ảnh, chọn checkpoint theo dev 1.000 ảnh.

Chạy trên PC (GPU), trong terminal đã activate venv:
    python scripts\\step5_train_m0.py

- Tham số đọc từ configs/config.yaml (đã chốt ở Bước 0).
- Kết quả: runs/<name>/ (mặc định runs/m0/; M0 chính thức là runs/m0_full/, weights/best.pt, results.csv, TIEN_DO.md, biểu đồ).
- Bị ngắt giữa chừng: chạy lại đúng lệnh trên, script train tiếp từ epoch dở.
- Hết VRAM ở batch 16: tự chạy lại với batch 8.
- Theo dõi: mở TIEN_DO.md, hoặc `tensorboard --logdir runs` rồi vào http://localhost:6006
"""
import argparse, csv, json, shutil, sys, time
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO, settings

ROOT = Path(__file__).resolve().parents[1]          # thư mục gốc của repo
CFG = yaml.safe_load(open(ROOT / "configs" / "config.yaml", encoding="utf-8"))
DATA = ROOT / "data" / "prepared" / "data_m0.yaml"
PROJECT = ROOT / "runs"
NAME = "m0"
RUN = PROJECT / NAME
PATIENCE = CFG["m0"]["patience"]


def fmt_t(s):
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


class Progress:
    """Ghi TIEN_DO.md sau mỗi epoch để theo dõi trong lúc train."""

    def __init__(self, n_train):
        self.n_train = n_train
        self.t_start = time.time()
        self.t_last = self.t_start
        self.times = []

    def __call__(self, trainer):
        now = time.time()
        self.times.append(now - self.t_last)
        self.t_last = now
        ep = trainer.epoch + 1
        total = trainer.epochs
        per_ep = sum(self.times[-5:]) / len(self.times[-5:])
        m = trainer.metrics or {}
        stop = getattr(trainer, "stopper", None)
        best_ep = stop.best_epoch if stop is not None else ep  # stopper đã đếm từ 1
        patience = stop.patience if stop is not None else 0
        left_patience = max(0, best_ep + patience - ep)
        mem = torch.cuda.max_memory_reserved() / 2**30 if torch.cuda.is_available() else 0
        lines = [
            "# Tiến độ train M0",
            "",
            f"- Cập nhật: {time.strftime('%H:%M:%S %d/%m/%Y')}",
            f"- Epoch: **{ep} / {total}** (dừng sớm nếu {patience} epoch liền không cải thiện; còn {left_patience} epoch kiên nhẫn)",
            f"- Thời gian/epoch: {fmt_t(per_ep)} · tốc độ ≈ {self.n_train / per_ep:.0f} ảnh/giây (gồm cả chấm dev)",
            f"- Đã chạy: {fmt_t(now - self.t_start)} · còn tối đa ≈ {fmt_t(per_ep * (total - ep))}"
            f" (nếu dừng sớm ≈ {fmt_t(per_ep * min(total - ep, left_patience))})",
            f"- Dev mAP50: **{m.get('metrics/mAP50(B)', 0):.4f}** · mAP50-95: {m.get('metrics/mAP50-95(B)', 0):.4f}"
            f" · precision {m.get('metrics/precision(B)', 0):.3f} · recall {m.get('metrics/recall(B)', 0):.3f}",
            f"- Tốt nhất tới giờ: epoch {best_ep} (fitness {float(trainer.best_fitness or 0):.4f})",
            f"- VRAM dùng nhiều nhất: {mem:.1f} GB · batch {trainer.batch_size}",
            "",
            "Chi tiết từng epoch: results.csv. Biểu đồ: tensorboard --logdir runs",
        ]
        (Path(trainer.save_dir) / "TIEN_DO.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def is_oom(e):
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


def train(batch, resume, workers):
    n_train = sum(1 for _ in open(ROOT / "data" / "prepared" / "lists" / "base.txt", encoding="utf-8"))
    if resume:
        model = YOLO(str(RUN / "weights" / "last.pt"))
    else:
        model = YOLO(CFG["model"]["weights"])
    model.add_callback("on_fit_epoch_end", Progress(n_train))
    if resume:
        return model.train(resume=True)
    m0 = CFG["m0"]
    return model.train(
        data=str(DATA), project=str(PROJECT), name=NAME, exist_ok=True,
        imgsz=CFG["model"]["imgsz"], batch=batch, epochs=m0["epochs_max"], patience=PATIENCE,
        optimizer=CFG["model"]["optimizer"], lr0=m0["lr0"], warmup_epochs=m0["warmup_epochs"],
        cos_lr=m0["cos_lr"], amp=CFG["model"]["amp"], seed=CFG["seed"], deterministic=True,
        workers=workers, cache=False, plots=True, verbose=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=CFG["model"]["batch"], help="16 chạy được (VRAM 5,7 GB) khi workers=4")
    ap.add_argument("--workers", type=int, default=4, help="số tiến trình đọc ảnh; Windows mỗi tiến trình tốn ~1-2 GB RAM ảo")
    ap.add_argument("--fresh", action="store_true", help="xóa run cũ, train lại từ đầu")
    ap.add_argument("--patience", type=int, default=CFG["m0"]["patience"],
                    help="dừng sớm sau N epoch không cải thiện; đặt = epochs để train đủ (có giai đoạn tắt mosaic, lr giảm hết)")
    ap.add_argument("--name", default="m0", help="tên thư mục run trong runs")
    a = ap.parse_args()
    global NAME, RUN, PATIENCE
    NAME, RUN, PATIENCE = a.name, PROJECT / a.name, a.patience
    if a.fresh and RUN.exists():
        shutil.rmtree(RUN)
        print("Đã xóa run cũ", RUN)
    assert torch.cuda.is_available(), "Không thấy GPU. Kiểm tra lại đã activate venv có torch cu128 chưa."
    print(f"GPU: {torch.cuda.get_device_name(0)} · dữ liệu: {DATA}")
    try:
        settings.update({"tensorboard": True})
    except Exception:
        pass

    last = RUN / "weights" / "last.pt"
    finished = (RUN / "KET_THUC.json").exists()
    if finished:
        print(f"M0 đã train xong trước đó: {RUN / 'weights' / 'best.pt'}. Xóa {RUN} nếu muốn train lại.")
        return
    resume = last.exists()
    if resume:
        print(f"Thấy {last} → train tiếp từ epoch đang dở.")

    batch = a.batch
    try:
        train(batch, resume, a.workers)
    except Exception as e:
        if not is_oom(e) or resume or batch <= 8:
            raise
        print("Hết VRAM ở batch", batch, "→ chạy lại từ đầu với batch 8")
        torch.cuda.empty_cache()
        batch = 8
        train(batch, False, a.workers)

    # tóm tắt
    rows = list(csv.DictReader(open(RUN / "results.csv", encoding="utf-8")))
    rows = [{k.strip(): v for k, v in r.items()} for r in rows]
    best = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))
    summary = {
        "epochs_run": len(rows),
        "best_epoch": int(float(best["epoch"])),
        "dev_mAP50": float(best["metrics/mAP50(B)"]),
        "dev_mAP50_95": float(best["metrics/mAP50-95(B)"]),
        "batch": batch,
        "best_weights": str(RUN / "weights" / "best.pt"),
        "finished_at": time.strftime("%H:%M %d/%m/%Y"),
    }
    (RUN / "KET_THUC.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(RUN / "TIEN_DO.md", "a", encoding="utf-8") as f:
        f.write(f"\n## ĐÃ XONG\n\n```\n{json.dumps(summary, indent=2, ensure_ascii=False)}\n```\n")
    print("XONG:", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":       # bắt buộc trên Windows (dataloader dùng nhiều tiến trình)
    sys.exit(main())
