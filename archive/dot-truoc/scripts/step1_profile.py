"""Bước 1 · Khảo sát: đọc nhãn train + val, ghi 1 dòng / ảnh vào profile.csv.
  python step1_profile.py --labels <thư mục chứa bdd100k_labels_images_*.json> --images <images/100k> --out <thư mục ra>
"""
import argparse, csv, glob, os, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bdd_stream import CLASSES, iter_frames, boxes_of, size_px


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cols = ["image", "split", "subdir", "weather", "timeofday", "scene", "n_boxes", "n_small", "n_tiny",
            "n_occluded", "n_truncated"] + ["n_" + c.replace(" ", "_") for c in CLASSES]
    with open(os.path.join(a.out, "profile.csv"), "w", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo)
        w.writerow(cols)
        for split in ("train", "val"):
            js = sorted(glob.glob(os.path.join(a.labels, f"*{split}*.json")))
            if not js:
                sys.exit(f"Không thấy file nhãn {split} trong {a.labels}")
            where = {os.path.basename(p): os.path.basename(os.path.dirname(p))
                     for p in glob.glob(os.path.join(a.images, split, "**", "*.jpg"), recursive=True)}
            n, missing = 0, 0
            for fr in iter_frames(js[0]):
                name = fr["name"]
                if name not in where:
                    missing += 1
                    continue
                at = fr.get("attributes") or {}
                bx = boxes_of(fr)
                sz = [size_px(b) for b in bx]
                cls = Counter(b[0] for b in bx)
                w.writerow([name, split, where[name], at.get("weather", ""), at.get("timeofday", ""),
                            at.get("scene", ""), len(bx), sum(s < 32 for s in sz), sum(s < 16 for s in sz),
                            sum(b[5] for b in bx), sum(b[6] for b in bx)] + [cls[i] for i in range(len(CLASSES))])
                n += 1
            print(f"{split}: {n} ảnh có nhãn + có ảnh; {missing} nhãn không thấy ảnh; "
                  f"{len(where) - n} ảnh không có nhãn", flush=True)


if __name__ == "__main__":
    main()
