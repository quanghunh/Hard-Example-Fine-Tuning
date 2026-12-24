"""Bước 4: chuyển nhãn BDD100K sang định dạng YOLO cho các tập đã chia ở Bước 2.

- Không chép ảnh (tiết kiệm ~3,5 GB). Mỗi tập là một file danh sách đường dẫn ảnh (lists/*.txt).
- Nhãn base/dev/test/holdout ghi vào thư mục "labels" song song với "images" để Ultralytics tự tìm:
    .../images_hf/images/100k/train/train_013/x.jpg  ->  .../images_hf/labels/100k/train/train_013/x.txt
- Nhãn pool ghi vào thư mục RIÊNG (pool_labels_hidden/), nên model và script chọn ảnh không thấy được.
  Khi một ảnh pool được chọn, reveal_labels() chép nhãn của nó sang thư mục "labels" (coi như vừa gán nhãn).

Chạy:  python step4_yolo.py --labels <thư mục json> --images <.../images/100k> --splits <out/splits>
                            --out <data/prepared> --root-for-lists "<thư mục gốc repo>"
"""
import argparse, codecs, json, os, shutil, sys, time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bdd_stream import CLASSES, W, H, iter_frames, boxes_of

SETS_VISIBLE = ["base", "dev", "test", "holdout"]


def iter_frames_from(path, offset=0, chunk=1 << 23):
    """Như bdd_stream.iter_frames nhưng chạy tiếp được từ một vị trí byte.
    Trả về (frame, byte_offset_sau_frame)."""
    dec = json.JSONDecoder()
    udec = codecs.getincrementaldecoder("utf-8")()
    with open(path, "rb") as f:
        f.seek(offset)
        base = offset          # byte offset của buf[0]
        buf, pos, started = "", 0, offset > 0
        while True:
            data = f.read(chunk)
            if pos:
                base += len(buf[:pos].encode("utf-8"))
                buf = buf[pos:]
                pos = 0
            buf += udec.decode(data, final=not data)
            if not started:
                i = buf.find("[")
                if i < 0:
                    if not data:
                        return
                    continue
                pos, started = i + 1, True
            while True:
                while pos < len(buf) and buf[pos] in " \r\n\t,":
                    pos += 1
                if pos >= len(buf) or buf[pos] == "]":
                    break
                try:
                    obj, end = dec.raw_decode(buf, pos)
                except json.JSONDecodeError:
                    break
                pos = end
                yield obj, (lambda b=base, s=buf[:end]: b + len(s.encode("utf-8")))
            if not data:
                return


def label_dir_for(images_root: Path) -> Path:
    # .../images_hf/images/100k  ->  .../images_hf/labels/100k
    parts = list(images_root.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts)


def yolo_lines(boxes):
    out = []
    for c, x1, y1, x2, y2, *_ in boxes:
        cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
        w, h = (x2 - x1) / W, (y2 - y1) / H
        out.append(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return out


def reveal_labels(rel_paths, hidden_dir: Path, labels_root: Path):
    """Mở nhãn cho các ảnh pool được chọn: chép từ thư mục ẩn sang thư mục labels."""
    n = 0
    for rel in rel_paths:
        src = hidden_dir / Path(rel).with_suffix(".txt")
        dst = labels_root / Path(rel).with_suffix(".txt")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--images", required=True, help=".../images_hf/images/100k")
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True, help="data/prepared")
    ap.add_argument("--root-local", required=True, help="thư mục gốc repo nhìn từ máy chạy script này")
    ap.add_argument("--root-for-lists", required=True, help="thư mục gốc repo nhìn từ máy train (Windows)")
    ap.add_argument("--budget", type=float, default=140, help="giây tối đa mỗi lần chạy")
    a = ap.parse_args()

    images_root = Path(a.images)
    labels_root = label_dir_for(images_root)
    out = Path(a.out)
    hidden = out / "pool_labels_hidden"
    lists = out / "lists"
    for d in (labels_root, hidden, lists):
        d.mkdir(parents=True, exist_ok=True)

    # ảnh -> tập
    which = {}
    for s in SETS_VISIBLE + ["pool"]:
        for line in open(Path(a.splits) / f"{s}.txt", encoding="utf-8"):
            rel = line.strip()
            if rel:
                which[Path(rel).name] = (s, rel)
    print(f"{len(which)} ảnh cần nhãn", flush=True)

    # chạy tiếp được: mỗi lần chạy tối đa --budget giây, lưu tiến độ vào step4_state.json
    state_f = out / "step4_state.json"
    if state_f.exists():
        state = json.loads(state_f.read_text(encoding="utf-8"))
    else:
        state = {"val": {"offset": 0, "done": False}, "train": {"offset": 0, "done": False},
                 "stats": {s: {} for s in SETS_VISIBLE + ["pool"]}, "n": 0}
    stats = {s: Counter(state["stats"][s]) for s in state["stats"]}

    def save():
        state["stats"] = {s: dict(c) for s, c in stats.items()}
        state_f.write_text(json.dumps(state), encoding="utf-8")

    t0 = time.time()
    for split in ("val", "train"):
        if state[split]["done"]:
            continue
        f = Path(a.labels) / f"bdd100k_labels_images_{split}.json"
        finished = True
        for fr, off in iter_frames_from(f, state[split]["offset"]):
            name = fr.get("name")
            if name in which:
                s, rel = which[name]
                bx = boxes_of(fr)
                dst = (hidden if s == "pool" else labels_root) / Path(rel).with_suffix(".txt")
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text("\n".join(yolo_lines(bx)) + "\n", encoding="utf-8")
                st = stats[s]
                st["images"] += 1
                st["boxes"] += len(bx)
                for b in bx:
                    st[CLASSES[b[0]]] += 1
                state["n"] += 1
                if state["n"] % 2000 == 0:
                    print(f"  {state['n']} ảnh, {time.time()-t0:.0f}s", flush=True)
            if time.time() - t0 > a.budget:
                state[split]["offset"] = off()
                finished = False
                break
        if not finished:
            save()
            print(f"TẠM DỪNG ở {split} byte {state[split]['offset']}, đã {state['n']} ảnh. Chạy lại để tiếp.")
            return
        state[split]["done"] = True
        save()
    assert state["n"] == len(which), f"số ảnh có nhãn {state['n']} != {len(which)}"

    # file danh sách ảnh (đường dẫn tuyệt đối trên máy train)
    rel_images = images_root.relative_to(Path(a.root_local)).as_posix()
    prefix = a.root_for_lists.rstrip("/") + "/" + rel_images + "/"
    for s in SETS_VISIBLE + ["pool"]:
        rels = [l.strip() for l in open(Path(a.splits) / f"{s}.txt", encoding="utf-8") if l.strip()]
        (lists / f"{s}.txt").write_text("\n".join(prefix + r for r in rels) + "\n", encoding="utf-8")

    # file yaml cho M0: train base, chọn checkpoint trên dev
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    lists_win = a.root_for_lists.rstrip("/") + "/" + out.relative_to(Path(a.root_local)).as_posix() + "/lists"
    for nm, tr, va in [("m0", "base", "dev"), ("eval_test", "base", "test"), ("eval_holdout", "base", "holdout")]:
        (out / f"data_{nm}.yaml").write_text(
            f"# Bước 4 – tự sinh. train={tr}, val={va}\n"
            f"train: {lists_win}/{tr}.txt\nval: {lists_win}/{va}.txt\nnc: {len(CLASSES)}\nnames:\n{names}\n",
            encoding="utf-8")

    # báo cáo
    rows = ["| Tập | Ảnh | Vật | " + " | ".join(CLASSES) + " |",
            "|---|---:|---:|" + "---:|" * len(CLASSES)]
    for s in SETS_VISIBLE + ["pool"]:
        st = stats[s]
        rows.append(f"| {s} | {st['images']} | {st['boxes']} | " + " | ".join(str(st[c]) for c in CLASSES) + " |")
    (out / "STEP4.md").write_text(
        "# Bước 4 · Nhãn YOLO\n\n"
        f"- Nhãn hiện (base/dev/test/holdout): `{labels_root}`\n"
        f"- Nhãn pool (ẩn): `{hidden}`\n- Danh sách ảnh: `{lists}`\n\n" + "\n".join(rows) + "\n",
        encoding="utf-8")
    print("\n".join(rows))
    print(f"xong sau {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
