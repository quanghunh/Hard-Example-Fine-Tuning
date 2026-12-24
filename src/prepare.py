"""Bước 1b · Chuẩn bị dữ liệu: chép ảnh, nhãn YOLO, nhãn đầy đủ để chấm, file danh sách.

  python src/prepare.py            (chạy sau split.py; cần data/bdd100k)

- Chép ảnh của mọi tập chính thức + toàn bộ val vào data/prepared/images/ (gói này mang lên RunPod được).
- Nhãn YOLO: train/test/val/val_full -> data/prepared/labels/ ; pool -> pool_labels_hidden/ (ẩn).
- Nhãn đầy đủ (kèm cờ bị che / cắt mép, cần cho phân loại lỗi): meta/gt_<tập>.pkl.gz,
  riêng pool để trong pool_labels_hidden/.
- File danh sách: x1_<tập>.txt (chạy thử), x10_<tập>.txt (chính thức), val_full.txt với dòng "./images/<split>/<sub>/<ảnh>".
Chạy lại an toàn: ảnh đã chép thì bỏ qua. --budget <giây>: dừng chép sau số giây đó (chạy lại để tiếp).
"""
import shutil, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import BDD, DS, CLASSES, W, H, CFG, save_pkl, read_list
from bdd_stream import iter_frames, boxes_of

IMG_SRC = BDD / "images_hf" / "images" / "100k"
LAB_SRC = BDD / "labels"


def yolo_lines(boxes):
    out = []
    for c, x1, y1, x2, y2, *_ in boxes:
        out.append(f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
    return out


def main():
    budget = float(sys.argv[sys.argv.index("--budget") + 1]) if "--budget" in sys.argv else 1e9
    big = CFG["split"]["max_scale"]
    sd = DS / "splits"
    sets = {s: read_list(sd / f"x{big}" / f"{s}.txt") for s in ("train", "test", "val", "pool")}
    sets["val_full"] = read_list(sd / "val_full.txt")
    # ảnh -> (tập chứa nó). val chính thức ⊂ val_full: nhãn ghi một lần ở labels/.
    rel_of_name = {}
    for s, rels in sets.items():
        for r in rels:
            rel_of_name[Path(r).name] = r
    pool_names = {Path(r).name for r in sets["pool"]}

    # 1) chép ảnh
    t0 = time.time()
    todo = list(rel_of_name.values())
    for i, rel in enumerate(todo):
        dst = DS / "images" / rel
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(IMG_SRC / rel, dst)
        if (i + 1) % 2000 == 0:
            print(f"  chép ảnh {i + 1}/{len(todo)} · {time.time() - t0:.0f}s", flush=True)
        if time.time() - t0 > budget:
            print(f"TẠM DỪNG sau {i + 1}/{len(todo)} ảnh. Chạy lại để chép tiếp.")
            return
    print(f"Ảnh: {len(todo)} ({time.time() - t0:.0f}s)")

    # 2) đọc nhãn gốc, ghi YOLO + gom nhãn đầy đủ
    boxes = {}
    for split in ("train", "val"):
        t1 = time.time()
        for fr in iter_frames(LAB_SRC / f"bdd100k_labels_images_{split}.json"):
            n = fr.get("name")
            if n in rel_of_name:
                boxes[n] = boxes_of(fr)
        print(f"Đọc nhãn {split}: {time.time() - t1:.0f}s")
    missing = [n for n in rel_of_name if n not in boxes]
    assert not missing, f"thiếu nhãn {len(missing)} ảnh, ví dụ {missing[:3]}"
    for n, rel in rel_of_name.items():
        root = DS / ("pool_labels_hidden" if n in pool_names else "labels")
        dst = (root / rel).with_suffix(".txt")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text("\n".join(yolo_lines(boxes[n])) + "\n", encoding="utf-8")

    for s, rels in sets.items():
        names = [Path(r).name for r in rels]
        img = np.concatenate([np.full(len(boxes[n]), i, np.int32) for i, n in enumerate(names)])
        arr = np.array([b for n in names for b in boxes[n]], dtype=np.float64).reshape(-1, 7)
        gt = {"names": names, "img": img, "cls": arr[:, 0].astype(np.int16), "xyxy": arr[:, 1:5].astype(np.float32),
              "occ": arr[:, 5].astype(bool), "trunc": arr[:, 6].astype(bool)}
        save_pkl(gt, (DS / ("pool_labels_hidden" if s == "pool" else "meta")) / f"gt_{s}.pkl.gz")
        print(f"  gt {s}: {len(names)} ảnh, {len(img)} vật")

    # 3) file danh sách (tương đối, mang đi được)
    for sc in (1, big):
        for s in ("train", "test", "val", "pool"):
            rels = read_list(sd / f"x{sc}" / f"{s}.txt")
            (DS / f"x{sc}_{s}.txt").write_text("\n".join("./images/" + r for r in rels) + "\n", encoding="utf-8")
    (DS / "val_full.txt").write_text("\n".join("./images/" + r for r in sets["val_full"]) + "\n", encoding="utf-8")
    print(f"XONG chuẩn bị dữ liệu: {DS} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
