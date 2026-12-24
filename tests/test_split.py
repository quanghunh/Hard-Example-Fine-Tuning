"""TC-09 … TC-11: chia tập theo 27 tầng (split.py)."""
import csv
import random
import sys
from collections import Counter

import pytest

import split as SP
from common import DS, RESULTS
from conftest import PROFILE_COLS, profile_row

TODS = [("daytime", 0.53), ("night", 0.40), ("dawn/dusk", 0.07)]
WXS = [("clear", 0.60), ("rainy", 0.15), ("undefined", 0.25)]
DENS = [(5, 0.22), (18, 0.57), (40, 0.21)]


def synth_rows(n, split="train", seed=0):
    """Kho giả có đủ 27 tầng, tỉ lệ lệch nhau như BDD100K (có tầng rất hiếm)."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        t = rng.choices([x for x, _ in TODS], [w for _, w in TODS])[0]
        w = rng.choices([x for x, _ in WXS], [p for _, p in WXS])[0]
        nb = rng.choices([x for x, _ in DENS], [p for _, p in DENS])[0]
        rows.append(profile_row(f"{split}_{i:06d}.jpg", t, w, n_boxes=nb, split=split, subdir=f"{split}_{i % 3}",
                                n_motorcycle=int(i % 97 == 0), n_truck=i % 3))
    return rows


def as_split_rows(rows):
    out = []
    for r in rows:
        r = dict(r)
        r["stratum"] = (SP.tod_group(r["timeofday"]), SP.wx_group(r["weather"]), SP.dens_group(r["n_boxes"]))
        out.append(r)
    return out


def test_tc09_stratified_dung_tong_va_dung_ti_le_tung_tang():
    rows = as_split_rows(synth_rows(5000))
    K = len(rows)
    Ks = Counter(r["stratum"] for r in rows)
    for N in (1, 37, 700, 1000, 3000):
        got = SP.stratified(rows, N, random.Random(42))
        assert len(got) == N                                         # đúng tổng
        assert len({r["image"] for r in got}) == N                    # không trùng ảnh
        ns = Counter(r["stratum"] for r in got)
        for s, k in Ks.items():                                      # n_s = N·K_s/K, làm tròn xuống, dồn phần lẻ
            exact = N * k / K
            assert int(exact) <= ns[s] <= int(exact) + 1, (N, s, ns[s], exact)


def test_tc09b_stratified_lam_tron_theo_phan_le_lon_nhat():
    rows = [{"image": f"{s}{i}", "stratum": s} for s, n in (("A", 5), ("B", 3), ("C", 2)) for i in range(n)]
    got = Counter(r["stratum"] for r in SP.stratified(rows, 3, random.Random(1)))
    # chính xác: A 1,5 · B 0,9 · C 0,6 → làm tròn xuống 1/0/0, thiếu 2 → dồn cho B (0,9) rồi C (0,6)
    assert got == Counter({"A": 1, "B": 1, "C": 1})


def test_tc09c_stratified_tat_dinh_theo_seed():
    rows = as_split_rows(synth_rows(2000))
    a = [r["image"] for r in SP.stratified(rows, 300, random.Random(42))]
    b = [r["image"] for r in SP.stratified(rows, 300, random.Random(42))]
    c = [r["image"] for r in SP.stratified(rows, 300, random.Random(43))]
    assert a == b and a != c


def test_tc10_load_profile_gan_tang(tmp_path):
    f = tmp_path / "p.csv"
    with open(f, "w", encoding="utf-8", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=PROFILE_COLS)
        w.writeheader()
        w.writerow(profile_row("a.jpg", "night", "foggy", n_boxes=26))
        w.writerow(profile_row("b.jpg", "dawn/dusk", "clear", n_boxes=10))
    rows = SP.load_profile(f)
    assert rows[0]["stratum"] == ("Đêm", "xấu", "đông") and rows[0]["n_boxes"] == 26
    assert rows[1]["stratum"] == ("Bình minh/hoàng hôn", "tốt", "thưa")


@pytest.fixture(scope="module")
def split_run(tmp_path_factory):
    """Chạy split.main() thật trên kho giả 24.000 ảnh train + 2.000 ảnh val."""
    d = tmp_path_factory.mktemp("split")
    f = d / "profile.csv"
    rows = synth_rows(24000, "train", seed=1) + synth_rows(2000, "val", seed=2)
    with open(f, "w", encoding="utf-8", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=PROFILE_COLS)
        w.writeheader()
        w.writerows(rows)
    old = sys.argv
    sys.argv = ["split.py", "--profile", str(f)]
    try:
        SP.main()
    finally:
        sys.argv = old
    sd = DS / "splits"
    read = lambda p: [l.strip() for l in open(p, encoding="utf-8") if l.strip()]
    sets = {sc: {k: read(sd / f"x{sc}" / f"{k}.txt") for k in ("train", "test", "val", "pool")} for sc in (1, 10)}
    return rows, sets, read(sd / "val_full.txt")


def test_tc11_split_main_dung_co_tap(split_run):
    _, sets, val_full = split_run
    assert {k: len(v) for k, v in sets[10].items()} == {"train": 7000, "test": 3000, "val": 1000, "pool": 10000}
    assert {k: len(v) for k, v in sets[1].items()} == {"train": 700, "test": 300, "val": 100, "pool": 1000}
    assert len(val_full) == 2000


def test_tc11b_split_main_khong_trung_va_dung_nguon(split_run):
    _, sets, _ = split_run
    for sc in (1, 10):
        allnames = [l for v in sets[sc].values() for l in v]
        assert len(allnames) == len(set(allnames)), f"trùng ảnh giữa các tập ở quy mô {sc}"
    for k in ("train", "test", "pool"):
        assert all(l.startswith("train/") for l in sets[10][k])
    assert all(l.startswith("val/") for l in sets[10]["val"])
    for k in sets[1]:                                           # bản nhỏ là tập con của bản chính thức
        assert set(sets[1][k]) <= set(sets[10][k])


def test_tc11c_split_main_ti_le_tang_khop_kho(split_run):
    rows, sets, _ = split_run
    st = {r["image"]: (SP.tod_group(r["timeofday"]), SP.wx_group(r["weather"]), SP.dens_group(r["n_boxes"]))
          for r in rows}
    src = {"train": [r for r in rows if r["split"] == "train"], "val": [r for r in rows if r["split"] == "val"]}
    for k, from_ in (("train", "train"), ("test", "train"), ("pool", "train"), ("val", "val")):
        K = len(src[from_])
        Ks = Counter(st[r["image"]] for r in src[from_])
        names = [l.rsplit("/", 1)[1] for l in sets[10][k]]
        ns = Counter(st[n] for n in names)
        N = len(names)
        worst = max(abs(ns[s] / N - Ks[s] / K) for s in Ks)
        assert worst < 0.002, f"{k}: tầng lệch {100 * worst:.2f} điểm %"      # < 0,2 điểm %
        assert all(ns[s] > 0 for s in Ks if N * Ks[s] / K >= 1)               # tầng nào đủ lớn cũng có ảnh


def test_tc11d_split_main_ghi_bao_cao_va_profile_loc(split_run):
    assert (RESULTS / "SPLIT.md").exists()
    kept = list(csv.DictReader(open(DS / "meta" / "profile.csv", encoding="utf-8")))
    assert len(kept) == 20000 + 2000                       # ảnh 4 tập chính thức + toàn bộ val
