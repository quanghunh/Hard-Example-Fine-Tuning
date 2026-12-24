"""TC-21 … TC-27: điểm chọn ảnh, k-center, chọn ảnh không nhìn nhãn, mở nhãn, hệ số trúng (loop.py)."""
from collections import Counter

import numpy as np
import pytest

import common as C
import loop as LP
from conftest import profile_row

CAR, PED, TRUCK = 2, 0, 3
EMPTY = np.zeros((0, 6), np.float32)


def boxes(*rows):
    """rows: (x1, y1, x2, y2, conf, cls)"""
    return np.array(rows, np.float32).reshape(-1, 6)


# ------------------------------------------------------------------ điểm bất định
def test_tc21_uncertainty_score_don_dieu():
    same = lambda c: {"o": boxes((0, 0, 50, 50, c, CAR)), "f": boxes((0, 0, 50, 50, 0.9, CAR))}
    assert LP.uncertainty_score({"o": EMPTY, "f": EMPTY}, 10) == 0.0
    assert LP.uncertainty_score(same(0.5), 10) == pytest.approx(0.5, abs=1e-6)          # entropy 1, lật khớp
    assert LP.uncertainty_score(same(0.99), 10) < LP.uncertainty_score(same(0.7), 10) < LP.uncertainty_score(same(0.5), 10)
    lech = {"o": boxes((0, 0, 50, 50, 0.9, CAR)), "f": boxes((200, 0, 250, 50, 0.9, CAR))}   # lật thì mất hộp
    khac_lop = {"o": boxes((0, 0, 50, 50, 0.9, CAR)), "f": boxes((0, 0, 50, 50, 0.9, TRUCK))}
    khop = {"o": boxes((0, 0, 50, 50, 0.9, CAR)), "f": boxes((0, 0, 50, 50, 0.9, CAR))}
    assert LP.uncertainty_score(lech, 10) > LP.uncertainty_score(khop, 10)
    assert LP.uncertainty_score(khac_lop, 10) == pytest.approx(LP.uncertainty_score(lech, 10))


def test_tc21b_uncertainty_score_chi_lay_top_k():
    o = boxes(*[(i * 60, 0, i * 60 + 50, 50, 0.5, CAR) for i in range(5)],
              *[(i * 60, 100, i * 60 + 50, 150, 0.999, CAR) for i in range(15)])
    pr = {"o": o, "f": o.copy()}
    assert LP.uncertainty_score(pr, 5) == pytest.approx(0.5, abs=1e-6)       # 5 hộp bất định nhất
    assert LP.uncertainty_score(pr, 20) < 0.2


# ------------------------------------------------------------------ điểm điểm yếu
def test_tc22_weakness_score_v1_tong_conf_nhom():
    pr = {"o": boxes((0, 0, 10, 10, 0.4, CAR), (0, 0, 10, 10, 0.3, CAR), (0, 0, 10, 10, 0.9, PED)), "f": EMPTY}
    assert LP.weakness_score(pr, [CAR]) == pytest.approx(0.7)
    assert LP.weakness_score(pr, [CAR], ok=False) == 0.0
    assert LP.weakness_score({"o": EMPTY, "f": EMPTY}, [CAR]) == 0.0


def test_tc22b_weakness_score_v2_theo_loai_loi():
    u = lambda t, g: {"type": t, "group": g}
    chong = {"o": boxes((0, 0, 100, 100, 0.8, CAR), (0, 0, 100, 95, 0.6, TRUCK)), "f": EMPTY}   # IoU 0,95, khác lớp
    xa = {"o": boxes((0, 0, 100, 100, 0.8, CAR), (500, 0, 600, 100, 0.6, TRUCK)), "f": EMPTY}
    cung_lop = {"o": boxes((0, 0, 100, 100, 0.8, TRUCK), (0, 0, 100, 95, 0.6, TRUCK)), "f": EMPTY}
    assert LP.weakness_score_v2(chong, u("L1", "xe lớn")) == pytest.approx(0.6)     # min(conf) của cặp
    assert LP.weakness_score_v2(xa, u("L1", "xe lớn")) == 0.0
    assert LP.weakness_score_v2(cung_lop, u("L1", "xe lớn")) == 0.0
    che = {"o": boxes((0, 0, 100, 100, 0.7, CAR), (50, 0, 150, 100, 0.5, PED)), "f": EMPTY}       # IoU 1/3 ≥ 0,3
    assert LP.weakness_score_v2(che, u("L5", "car")) == pytest.approx(0.7)
    assert LP.weakness_score_v2(xa, u("L5", "car")) == 0.0
    assert LP.weakness_score_v2(xa, u("L6", "car"), hard_ok=False) == 0.0
    assert LP.weakness_score_v2(xa, u("L6", "car"), hard_ok=True) == pytest.approx(0.8)
    assert LP.weakness_score_v2(xa, u("L7", "car")) == pytest.approx(0.8)
    assert LP.weakness_score_v2(xa, u("L2", "pedestrian")) == 0.0                   # không có hộp của nhóm


# ------------------------------------------------------------------ k-center
def test_tc23_k_center_dung_so_luong_khong_trung():
    rng = np.random.default_rng(0)
    names = [f"n{i}" for i in range(40)]
    got = LP.k_center(names, rng.normal(size=(40, 8)), 12, ["A"] * 40, cap=100)
    assert len(got) == 12 and len(set(got)) == 12
    assert sorted(LP.k_center(names[:5], rng.normal(size=(5, 8)), 12, ["A"] * 5, cap=100)) == names[:5]


def test_tc23b_k_center_ton_trong_tran_moi_tang():
    rng = np.random.default_rng(1)
    names = [f"n{i}" for i in range(30)]
    strata = ["A"] * 10 + ["B"] * 10 + ["C"] * 10
    feats = rng.normal(size=(30, 8))
    feats[:10] *= 10                                       # tầng A trải rộng nhất: không có trần sẽ bị dồn vào A
    got = LP.k_center(names, feats, 9, strata, cap=3)
    cnt = Counter(strata[names.index(n)] for n in got)
    assert cnt == Counter({"A": 3, "B": 3, "C": 3})
    one = LP.k_center(names[:10], feats[:10], 6, ["A"] * 10, cap=2)     # trần không thể giữ: vẫn đủ k ảnh
    assert len(one) == 6


def test_tc23c_k_center_chon_da_dang():
    feats = np.array([[1, 0.01], [1, 0.02], [1, 0.03], [0.01, 1], [0.02, 1]], float)
    got = LP.k_center(list("abcde"), feats, 2, ["s"] * 5, cap=5)
    assert got[0] == "a" and got[1] in ("d", "e")         # điểm thứ hai thuộc cụm còn lại


# ------------------------------------------------------------------ ngân sách
def test_tc24_ngan_sach_moi_vong(root):
    assert (LP.budget(C.Ctx(10, "t")), LP.need_per_weakness(C.Ctx(10, "t"))) == (1000, 300)
    assert (LP.budget(C.Ctx(1, "t")), LP.need_per_weakness(C.Ctx(1, "t"))) == (100, 30)


# ------------------------------------------------------------------ chọn ảnh không nhìn nhãn
@pytest.fixture
def pool_setup(write_profile, monkeypatch):
    rng = np.random.default_rng(3)
    tods = ["daytime", "night", "dawn/dusk"]
    wxs = ["clear", "rainy", "undefined"]
    names = [f"pool_{i:04d}.jpg" for i in range(400)]
    write_profile([profile_row(n, tods[i % 3], wxs[(i // 3) % 3]) for i, n in enumerate(names)])
    preds = {}
    for i, n in enumerate(names):
        k = int(rng.integers(0, 12))
        o = np.zeros((k, 6), np.float32)
        x = rng.uniform(0, 1000, k)
        o[:, 0], o[:, 1], o[:, 2], o[:, 3] = x, 100, x + 80, 180
        o[:, 4] = rng.uniform(0.05, 0.95, k)
        o[:, 5] = rng.choice([CAR, TRUCK, PED], k)
        preds[n] = {"o": o, "f": o.copy()}
    lines = [f"./images/train/p/{n}" for n in names]
    monkeypatch.setattr(LP, "embed", lambda w, paths, batch=32: np.random.default_rng(len(paths)).normal(size=(len(paths), 16)))
    hidden = C.DS / "pool_labels_hidden" / "train" / "p"
    assert not any(hidden.glob("pool_*.txt"))             # không có nhãn pool nào: chọn ảnh buộc phải không dùng nhãn
    return lines, preds


def test_tc25_select_dung_thanh_phan_60_30_10(root, pool_setup):
    lines, preds = pool_setup
    ctx = C.Ctx(1, "sel")
    weak = [{"type": "L2", "group": "car", "cond": None}, {"type": "L7", "group": "xe lớn", "cond": None}]
    sel, comp, part_of = LP.select(ctx, "w.pt", lines, preds, weak, seed=42, mode="v2")
    assert len(sel) == len(set(sel)) == LP.budget(ctx) == 100
    assert comp == {"điểm yếu L2×car": 30, "điểm yếu L7×xe lớn": 30, "bất định": 30, "ngẫu nhiên": 10}
    assert set(sel) <= set(lines)
    assert Counter(part_of.values()) == Counter(comp)


def test_tc25b_select_tat_dinh_va_ton_trong_tran_tang(root, pool_setup):
    lines, preds = pool_setup
    ctx = C.Ctx(1, "sel")
    weak = [{"type": "L2", "group": "car", "cond": None}, {"type": "L7", "group": "xe lớn", "cond": None}]
    a = LP.select(ctx, "w.pt", lines, preds, weak, seed=42, mode="v2")
    b = LP.select(ctx, "w.pt", lines, preds, weak, seed=42, mode="v2")
    assert a[0] == b[0]
    tags = C.profile()
    cap = max(1, int(C.CFG["loop"]["max_share_per_stratum"] * 30))
    for part in ("điểm yếu L2×car", "điểm yếu L7×xe lớn", "bất định"):
        got = [n for n, p in a[2].items() if p == part]
        st = Counter((C.tod_group(tags[n]["timeofday"]), C.wx_group(tags[n]["weather"]),
                      C.dens_group(int((preds[n]["o"][:, 4] >= 0.25).sum()))) for n in got)
        assert max(st.values()) <= cap


# ------------------------------------------------------------------ mở nhãn
def test_tc26_reveal_chi_mo_nhan_anh_duoc_chon(root):
    hidden = C.DS / "pool_labels_hidden" / "train" / "rv"
    hidden.mkdir(parents=True, exist_ok=True)
    names = [f"rv_{i}.jpg" for i in range(5)]
    for n in names:
        (hidden / n.replace(".jpg", ".txt")).write_text("2 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    LP.reveal([f"./images/train/rv/{n}" for n in names[:2]])
    opened = sorted(p.name for p in (C.DS / "labels" / "train" / "rv").glob("*.txt"))
    assert opened == ["rv_0.txt", "rv_1.txt"]             # 3 ảnh không được chọn vẫn giấu nhãn


# ------------------------------------------------------------------ hệ số trúng
def test_tc27_errs_per_image():
    d, tot = LP.errs_per_image([{"type": "L1", "group": "car", "img": 0}, {"type": "L1", "group": "car", "img": 0},
                                {"type": "L8", "group": "car", "img": 2}], 3)
    assert d[("L1", "car")].tolist() == [2, 0, 0] and tot.tolist() == [2, 0, 1]


def test_tc27b_hit_rate_he_so_trung(root, write_profile, gt_factory, pred_factory):
    test_names = [f"t{i}.jpg" for i in range(4)]
    sel_names = ["s0.jpg", "s1.jpg", "s2.jpg", "s3.jpg"]
    write_profile([profile_row(n) for n in test_names + sel_names])
    big = lambda i, x: (i, CAR, x, 0, x + 100, 100)          # ô tô to, ban ngày, không che → nếu sót là L7
    test_gt = gt_factory(test_names, [big(i, 0) for i in range(4)])                 # 1 lỗi L7×car mỗi ảnh
    test_P = pred_factory(test_names, [])
    pool_gt = gt_factory(sel_names, [big(0, 0), big(0, 200), big(1, 0), big(1, 200),  # 2 lỗi mỗi ảnh
                                     (2, PED, 0, 0, 40, 100), (3, PED, 0, 0, 40, 100)])
    C.save_pkl(pool_gt, C.DS / "pool_labels_hidden" / "gt_pool.pkl.gz")
    preds = {n: {"o": EMPTY, "f": EMPTY} for n in sel_names}
    part_of = {"s0.jpg": "điểm yếu L7×car", "s1.jpg": "điểm yếu L7×car", "s2.jpg": "ngẫu nhiên", "s3.jpg": "ngẫu nhiên"}
    rows = LP.hit_rate(None, preds, [f"./images/train/p/{n}" for n in sel_names], part_of,
                       [{"type": "L7", "group": "car"}], test_P, test_gt)
    by = {r["phần"]: r for r in rows}
    assert by["điểm yếu L7×car"]["L7×car"] == {"chọn": 2.0, "test": 1.0, "hệ số": 2.0}
    assert by["ngẫu nhiên"]["L7×car"]["hệ số"] == 0.0
    assert by["điểm yếu L7×car"]["lỗi/ảnh test"] == 1.0


def test_tc25c_select_khi_pool_it_anh_co_diem_yeu_phan_ngau_nhien_bu_vao(root, pool_setup):
    """Ghi nhận hành vi: nếu chỉ vài ảnh có điểm > 0 cho một điểm yếu, phần đó nhỏ hơn 30% và phần ngẫu nhiên
    bù cho đủ ngân sách. Lần chạy chính thức không gặp trường hợp này (TC-33: luôn 300/300/300/100)."""
    lines, preds = pool_setup
    ctx = C.Ctx(1, "sel")
    for i, n in enumerate(sorted(preds)):                  # chỉ 5 ảnh có hộp xe lớn
        o = preds[n]["o"]
        o[o[:, 5] == TRUCK, 5] = CAR if i >= 5 else TRUCK
        if i < 5 and not (o[:, 5] == TRUCK).any():
            preds[n]["o"] = boxes((0, 0, 80, 80, 0.9, TRUCK))
    weak = [{"type": "L2", "group": "car", "cond": None}, {"type": "L7", "group": "xe lớn", "cond": None}]
    sel, comp, _ = LP.select(ctx, "w.pt", lines, preds, weak, seed=42, mode="v2")
    assert len(sel) == len(set(sel)) == 100
    assert comp["điểm yếu L7×xe lớn"] == 5 and comp["ngẫu nhiên"] == 35
