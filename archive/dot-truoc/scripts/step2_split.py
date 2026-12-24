"""Bước 2 + 3 · Chia 5 tập theo tầng và đếm lát cắt test, từ profile.csv của Bước 1.
  python step2_split.py --profile <out/profile.csv> --out <thư mục ra> [--seed 42]

Tầng = thời điểm (ngày / đêm / bình minh-hoàng hôn) × thời tiết (tốt / xấu / không rõ) × mật độ (thưa / vừa / đông).
  - thời điểm "undefined" (172 ảnh, 0,2%) gộp vào "ngày".
  - thời tiết: tốt = clear, partly cloudy, overcast; xấu = rainy, snowy, foggy; không rõ = undefined.
  - mật độ: thưa <= 10 vật, vừa 11-25, đông > 25.
Mỗi tập lấy từ mỗi tầng số ảnh = tỉ lệ tầng trong nguồn × cỡ tập (làm tròn theo phần dư lớn nhất).
"""
import argparse, csv, os, random
from collections import Counter, defaultdict

TOD = {"daytime": "Ngày", "undefined": "Ngày", "": "Ngày", "night": "Đêm", "dawn/dusk": "Bình minh/hoàng hôn"}
WX_GOOD, WX_BAD = {"clear", "partly cloudy", "overcast"}, {"rainy", "snowy", "foggy"}
TODS = ["Ngày", "Đêm", "Bình minh/hoàng hôn"]
WXS = ["tốt", "xấu", "không rõ"]
DENS = ["thưa (≤10)", "vừa (11–25)", "đông (>25)"]
SIZES = {"base": ("train", 3000), "dev": ("train", 1000), "pool": ("train", 20000),
         "test": ("val", 5000), "holdout": ("val", None)}
WEAK = ("n_rider", "n_motorcycle", "n_bicycle")


def wx(w):
    return "tốt" if w in WX_GOOD else ("xấu" if w in WX_BAD else "không rõ")


def dens(n):
    return DENS[0] if n <= 10 else (DENS[1] if n <= 25 else DENS[2])


def stratified(rows, n, rng):
    groups = defaultdict(list)
    for r in rows:
        groups[r["stratum"]].append(r)
    total = len(rows)
    alloc = {k: n * len(v) / total for k, v in groups.items()}
    take = {k: int(x) for k, x in alloc.items()}
    for k in sorted(alloc, key=lambda k: (alloc[k] - take[k], k), reverse=True)[: n - sum(take.values())]:
        take[k] += 1
    out = []
    for k in sorted(groups):
        v = groups[k][:]
        rng.shuffle(v)
        out += v[: take[k]]
    return out


SLICES = [  # (tên, cấp, hàm) — cấp "ảnh": đếm ảnh thỏa; cấp "vật": đếm vật
    ("Tổng thể", "ảnh", lambda r: True),
    ("Vật nhỏ (<32 px)", "vật", "n_small"),
    ("Vật rất nhỏ (<16 px)", "vật", "n_tiny"),
    ("Vật bị che", "vật", "n_occluded"),
    ("Ảnh nhiều vật nhỏ (≥60% vật <32 px)", "ảnh", lambda r: r["n_small"] >= 0.6 * r["n_boxes"]),
    ("Ảnh đông (>25 vật)", "ảnh", lambda r: r["n_boxes"] > 25),
    ("Ảnh thưa (≤10 vật)", "ảnh", lambda r: r["n_boxes"] <= 10),
    ("Có lớp yếu (rider/xe máy/xe đạp)", "ảnh", lambda r: any(r[k] for k in WEAK)),
    ("Có rider", "ảnh", lambda r: r["n_rider"] > 0),
    ("Có xe máy", "ảnh", lambda r: r["n_motorcycle"] > 0),
    ("Có xe đạp", "ảnh", lambda r: r["n_bicycle"] > 0),
    ("Có bus", "ảnh", lambda r: r["n_bus"] > 0),
    ("Đêm", "ảnh", lambda r: r["tod"] == "Đêm"),
    ("Bình minh/hoàng hôn", "ảnh", lambda r: r["tod"] == "Bình minh/hoàng hôn"),
    ("Thời tiết xấu (mưa/tuyết/sương)", "ảnh", lambda r: r["wx"] == "xấu"),
    ("Cao tốc", "ảnh", lambda r: r["scene"] == "highway"),
]


def fmt(x):
    return f"{x:,}".replace(",", ".")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rows = []
    with open(a.profile, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k, v in r.items():
                if k.startswith("n_"):
                    r[k] = int(v)
            r["tod"] = TOD.get(r["timeofday"], "Ngày")
            r["wx"] = wx(r["weather"])
            r["dens"] = dens(r["n_boxes"])
            r["stratum"] = (r["tod"], r["wx"], r["dens"])
            rows.append(r)
    rng = random.Random(a.seed)
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    sets = {}
    sets["test"] = stratified(va, 5000, rng)
    used = {r["image"] for r in sets["test"]}
    sets["holdout"] = [r for r in va if r["image"] not in used]
    rest = tr
    for name in ("base", "dev", "pool"):
        sets[name] = stratified(rest, SIZES[name][1], rng)
        got = {r["image"] for r in sets[name]}
        rest = [r for r in rest if r["image"] not in got]
    names = [r["image"] for v in sets.values() for r in v]
    assert len(names) == len(set(names)), "Có ảnh trùng giữa các tập!"

    sd = os.path.join(a.out, "splits")
    os.makedirs(sd, exist_ok=True)
    for k, v in sets.items():
        with open(os.path.join(sd, f"{k}.txt"), "w") as f:
            f.write("\n".join(f"{r['split']}/{r['subdir']}/{r['image']}" for r in v) + "\n")
    with open(os.path.join(sd, "unused_train.txt"), "w") as f:
        f.write("\n".join(f"train/{r['subdir']}/{r['image']}" for r in rest) + "\n")

    order = ["base", "dev", "pool", "test", "holdout"]
    md = ["# Kết quả chia tập (seed %d)" % a.seed, ""]
    # Bảng tổng quan
    md += ["## 1. Tổng quan các tập", "",
           "| Tập | Lấy từ | Số ảnh | Số vật | Vật/ảnh | Đêm | Thời tiết xấu | Ảnh đông | Ảnh thưa | Có lớp yếu | Xe máy | Rider | Xe đạp |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    src = {"train": tr, "val": va}
    for k in ["Kho train (nguồn)"] + order[:3] + ["Kho val (nguồn)"] + order[3:]:
        v = src["train"] if k.startswith("Kho train") else src["val"] if k.startswith("Kho val") else sets[k]
        n = len(v)
        nb = sum(r["n_boxes"] for r in v)
        p = lambda c: f"{100 * c / n:.1f}%"
        md.append(f"| {k} | {'train' if k in ('base','dev','pool') or k.startswith('Kho train') else 'val'} | {fmt(n)} | {fmt(nb)} | {nb / n:.1f} | "
                  f"{p(sum(r['tod'] == 'Đêm' for r in v))} | {p(sum(r['wx'] == 'xấu' for r in v))} | "
                  f"{p(sum(r['n_boxes'] > 25 for r in v))} | {p(sum(r['n_boxes'] <= 10 for r in v))} | "
                  f"{p(sum(any(r[w] for w in WEAK) for r in v))} | {fmt(sum(r['n_motorcycle'] for r in v))} | "
                  f"{fmt(sum(r['n_rider'] for r in v))} | {fmt(sum(r['n_bicycle'] for r in v))} |")
    md.append("")
    # Bảng 27 ô
    md += ["## 2. Số ảnh từng ô (thời điểm · thời tiết × mật độ)", "",
           "Mỗi ô ghi: **kho train → base / dev / pool** và **kho val → test / holdout**.", ""]
    for d in DENS:
        pass
    md += ["| Thời điểm · thời tiết | Mật độ | Kho train | % | base | dev | pool | Kho val | % | test | holdout |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    cnt = {k: Counter(r["stratum"] for r in v) for k, v in sets.items()}
    ctr, cva = Counter(r["stratum"] for r in tr), Counter(r["stratum"] for r in va)
    for t in TODS:
        for w in WXS:
            for d in DENS:
                s = (t, w, d)
                md.append(f"| {t} · {w} | {d} | {fmt(ctr[s])} | {100 * ctr[s] / len(tr):.2f}% | {cnt['base'][s]} | "
                          f"{cnt['dev'][s]} | {cnt['pool'][s]} | {fmt(cva[s])} | {100 * cva[s] / len(va):.2f}% | "
                          f"{cnt['test'][s]} | {cnt['holdout'][s]} |")
    md += [f"| **Tổng** | | {fmt(len(tr))} | 100% | {len(sets['base'])} | {len(sets['dev'])} | {fmt(len(sets['pool']))} | "
           f"{fmt(len(va))} | 100% | {fmt(len(sets['test']))} | {fmt(len(sets['holdout']))} |", ""]
    # Lát cắt
    md += ["## 3. Lát cắt (đếm trên từng tập)", "",
           "Cấp *ảnh*: số ảnh thỏa điều kiện (kèm số vật trong các ảnh đó). Cấp *vật*: số vật thỏa điều kiện.", "",
           "| Lát cắt | Cấp | test | holdout | dev |", "|---|---|---:|---:|---:|"]
    sl_dir = os.path.join(a.out, "slices_test")
    os.makedirs(sl_dir, exist_ok=True)
    slice_rows = []
    for i, (name, lvl, fn) in enumerate(SLICES):
        cells = []
        for k in ("test", "holdout", "dev"):
            v = sets[k]
            if lvl == "vật":
                c = sum(r[fn] for r in v)
                cells.append(f"{fmt(c)} vật")
                slice_rows.append([name, lvl, k, "", c])
            else:
                sel = [r for r in v if fn(r)]
                nb = sum(r["n_boxes"] for r in sel)
                cells.append(f"{fmt(len(sel))} ảnh ({fmt(nb)} vật)")
                slice_rows.append([name, lvl, k, len(sel), nb])
                if k == "test":
                    with open(os.path.join(sl_dir, f"{i:02d}.txt"), "w", encoding="utf-8") as f:
                        f.write(f"# {name}\n" + "\n".join(r["image"] for r in sel) + "\n")
        md.append(f"| {name} | {lvl} | " + " | ".join(cells) + " |")
    md.append("")
    with open(os.path.join(a.out, "slices.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["slice", "level", "set", "n_images", "n_objects"])
        w.writerows(slice_rows)
    with open(os.path.join(a.out, "SPLIT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
