"""Bước 1 · Chia tập 7:3:1 + pool 10 theo 27 tầng (thời điểm × thời tiết × mật độ).

  python src/split.py --profile data/profile.csv

- Chia bản chính thức trước: train 7.000, test 3.000, pool 10.000 (từ train BDD), val 1.000 (từ val BDD).
- Bản chạy thử bốc theo tầng TỪ BÊN TRONG từng tập chính thức: 700 / 300 / 1.000 / 100.
- Số ảnh tầng s: n_s = N × K_s / K, làm tròn xuống, phần thiếu dồn cho tầng có phần lẻ lớn nhất.
- Ghi: data/prepared/splits/x{1,10}/{train,test,val,pool}.txt (đường dẫn split/subdir/ảnh),
       splits/val_full.txt (toàn bộ val, cho bảng phụ), results/SPLIT.md
"""
import argparse, csv, random, shutil, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import CFG, DS, RESULTS, RUN_LABEL, tod_group, wx_group, dens_group, fmt

TODS = ["Ngày", "Đêm", "Bình minh/hoàng hôn"]
WXS = ["tốt", "xấu", "không rõ"]
DENS = ["thưa", "vừa", "đông"]
WEAK = ("n_rider", "n_motorcycle", "n_bicycle")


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


def load_profile(path):
    rows = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        for k, v in r.items():
            if k.startswith("n_"):
                r[k] = int(v)
        r["stratum"] = (tod_group(r["timeofday"]), wx_group(r["weather"]), dens_group(r["n_boxes"]))
        rows.append(r)
    return rows


def summary_row(label, src, v):
    n = len(v)
    nb = sum(r["n_boxes"] for r in v)
    p = lambda c: f"{100 * c / n:.1f}%"
    return (f"| {label} | {src} | {fmt(n)} | {fmt(nb)} | {nb / n:.1f} | {p(sum(r['stratum'][0] == 'Đêm' for r in v))} | "
            f"{p(sum(r['stratum'][1] == 'xấu' for r in v))} | {p(sum(r['n_boxes'] > 25 for r in v))} | "
            f"{p(sum(r['n_boxes'] <= 10 for r in v))} | {p(sum(any(r[w] for w in WEAK) for r in v))} | "
            f"{fmt(sum(r['n_motorcycle'] for r in v))} | {fmt(sum(r['n_rider'] for r in v))} | "
            f"{fmt(sum(r['n_bicycle'] for r in v))} | {fmt(sum(r['n_truck'] for r in v))} | {fmt(sum(r['n_bus'] for r in v))} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True, help="profile.csv do survey.py tạo (khảo sát toàn bộ BDD100K)")
    a = ap.parse_args()
    seed = CFG["seed"]
    S = CFG["split"]
    big = S["max_scale"]
    rows = load_profile(a.profile)
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    src = {"train": tr, "val": va}

    rng = random.Random(seed)
    sets = {big: {}}
    rest = tr
    for name in ("train", "test", "pool"):           # cùng nguồn train BDD, bốc lần lượt, không trùng
        sets[big][name] = stratified(rest, S["base_sizes"][name] * big, rng)
        got = {r["image"] for r in sets[big][name]}
        rest = [r for r in rest if r["image"] not in got]
    sets[big]["val"] = stratified(va, S["base_sizes"]["val"] * big, rng)
    sets[1] = {}
    for name in ("train", "test", "pool", "val"):    # bản local: tập con theo tầng của bản chính thức
        sets[1][name] = stratified(sets[big][name], S["base_sizes"][name], random.Random(seed + 1))

    for sc in sets:
        names = [r["image"] for v in sets[sc].values() for r in v]
        assert len(names) == len(set(names)), f"Có ảnh trùng giữa các tập ở ×{sc}!"
    for name in sets[1]:
        assert {r["image"] for r in sets[1][name]} <= {r["image"] for r in sets[big][name]}

    sd = DS / "splits"
    for sc in sets:
        d = sd / f"x{sc}"
        d.mkdir(parents=True, exist_ok=True)
        for k, v in sets[sc].items():
            (d / f"{k}.txt").write_text("\n".join(f"{r['split']}/{r['subdir']}/{r['image']}" for r in v) + "\n")
    (sd / "val_full.txt").write_text("\n".join(f"val/{r['subdir']}/{r['image']}" for r in va) + "\n")
    (DS / "meta").mkdir(parents=True, exist_ok=True)
    keep = {r["image"] for v in sets[big].values() for r in v} | {r["image"] for r in va}
    with open(a.profile, encoding="utf-8") as fi, open(DS / "meta" / "profile.csv", "w", encoding="utf-8", newline="") as fo:
        rd = csv.reader(fi)
        w = csv.writer(fo)
        hdr = next(rd)
        w.writerow(hdr)
        for r in rd:
            if r[0] in keep:
                w.writerow(r)

    # ------------------------------------------------ báo cáo
    order = ["train", "test", "val", "pool"]
    md = [f"# Kết quả chia tập (seed {seed})", "",
          "Tỉ lệ train:test:val = 7:3:1, pool = 10. Train, test, pool lấy từ train BDD100K; val lấy từ val BDD100K.",
          "Bản chạy thử là tập con theo tầng của bản chính thức.", "",
          "## 1. Tổng quan", "",
          "| Tập | Lấy từ | Số ảnh | Số vật | Vật/ảnh | Đêm | Thời tiết xấu | Ảnh đông | Ảnh thưa | Có lớp yếu | Xe máy | Rider | Xe đạp | Truck | Bus |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    md.append(summary_row("Kho train BDD", "train", tr))
    md.append(summary_row("Kho val BDD", "val", va))
    for sc in (big, 1):
        for k in order:
            md.append(summary_row(f"**{k}** · {RUN_LABEL.get(sc, sc)}", S["source"][k], sets[sc][k]))
    md += ["", "## 2. Số ảnh từng tầng", "",
           "| Thời điểm · thời tiết | Mật độ | Kho train | % | train | test | pool | Kho val | % | val | train thử | test thử | pool thử | val thử |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    cnt = {(sc, k): Counter(r["stratum"] for r in v) for sc in sets for k, v in sets[sc].items()}
    ctr, cva = Counter(r["stratum"] for r in tr), Counter(r["stratum"] for r in va)
    for t in TODS:
        for w in WXS:
            for d in DENS:
                s = (t, w, d)
                md.append(f"| {t} · {w} | {d} | {fmt(ctr[s])} | {100 * ctr[s] / len(tr):.2f}% | "
                          f"{cnt[(big, 'train')][s]} | {cnt[(big, 'test')][s]} | {cnt[(big, 'pool')][s]} | "
                          f"{fmt(cva[s])} | {100 * cva[s] / len(va):.2f}% | {cnt[(big, 'val')][s]} | "
                          f"{cnt[(1, 'train')][s]} | {cnt[(1, 'test')][s]} | {cnt[(1, 'pool')][s]} | {cnt[(1, 'val')][s]} |")
    out = RESULTS
    out.mkdir(parents=True, exist_ok=True)
    (out / "SPLIT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:20]))
    print(f"\nĐã ghi {sd} và {out / 'SPLIT.md'}")


if __name__ == "__main__":
    main()
