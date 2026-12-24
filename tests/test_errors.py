"""TC-12 … TC-16: phân 8 loại lỗi, xếp ưu tiên điểm yếu, quy tắc chốt (errors.py, loop.de_xuat)."""
from collections import Counter

import numpy as np
import pytest

import common as C
import errors as ER
import loop as LP
from conftest import profile_row

CAR, PED, RIDER, TRUCK, TRAIN = 2, 0, 1, 3, 5


@pytest.fixture
def case_8_loai(write_profile, gt_factory, pred_factory):
    """Hai ảnh: a.jpg ban ngày trời tốt, b.jpg ban đêm. Mỗi vật được bố trí để rơi đúng vào một loại lỗi."""
    write_profile([profile_row("a.jpg"), profile_row("b.jpg", timeofday="night")])
    names = ["a.jpg", "b.jpg"]
    gt = gt_factory(names, [
        (0, CAR, 0, 0, 100, 100),            # g0  L1: có hộp truck trùng khít
        (0, CAR, 200, 0, 300, 100),          # g1  L2: hộp car IoU 0,4
        (0, PED, 400, 0, 410, 10),           # g2  L3: 10 px
        (0, PED, 450, 0, 470, 20),           # g3  L4: 20 px
        (0, CAR, 500, 0, 550, 50, True),     # g4  L5: 50 px, bị che
        (0, CAR, 600, 0, 650, 50),           # g5  L7: 50 px, ban ngày, rõ
        (0, CAR, 700, 0, 760, 60),           # g6  tìm đúng
        (0, TRAIN, 800, 0, 900, 100),        # g7  lớp train: không thuộc nhóm nào, không tính
        (1, CAR, 0, 0, 50, 50),              # g8  L6: ban đêm, không che
        (1, CAR, 100, 0, 150, 50, False, True),  # g9 L5: cắt mép (xét trước L6)
        (1, RIDER, 300, 300, 310, 310),      # g10 L3: rất nhỏ (kích thước xét trước điều kiện khó)
    ])
    P = pred_factory(names, [
        (0, TRUCK, 0.90, 0, 0, 100, 100),    # giải thích L1 của g0, không phải báo nhầm
        (0, CAR, 0.80, 200, 0, 240, 100),    # giải thích L2 của g1
        (0, CAR, 0.70, 700, 0, 760, 60),     # khớp g6
        (0, CAR, 0.60, 1000, 300, 1050, 350),  # L8: không có vật
        (0, CAR, 0.10, 1100, 300, 1150, 350),  # dưới ngưỡng 0,25: bỏ qua
        (1, PED, 0.30, 600, 600, 640, 700),  # L8 ở ảnh đêm
    ])
    return P, gt


def test_tc12_classify_moi_loai_L1_L8_deu_co_ca(case_8_loai):
    P, gt = case_8_loai
    errs, n_obj, n_tp = ER.classify(P, gt)
    by = Counter(e["type"] for e in errs)
    assert by == Counter({"L1": 1, "L2": 1, "L3": 2, "L4": 1, "L5": 2, "L6": 1, "L7": 1, "L8": 2})
    assert n_tp == 1
    l1 = next(e for e in errs if e["type"] == "L1")
    assert l1["confused_as"] == "truck" and l1["group"] == "car"
    assert {e["group"] for e in errs if e["type"] == "L3"} == {"pedestrian", "lớp yếu"}
    assert n_obj == Counter({"car": 7, "pedestrian": 2, "lớp yếu": 1})   # lớp train không vào nhóm nào


def test_tc12b_classify_khong_dem_trung(case_8_loai):
    """Tổng lỗi = số vật bị sót (thuộc 9 lớp) + số hộp báo nhầm chưa được giải thích bởi L1/L2."""
    P, gt = case_8_loai
    errs, n_obj, n_tp = ER.classify(P, gt)
    n_missed = sum(n_obj.values()) - n_tp
    n_fp = sum(e["type"] == "L8" for e in errs)
    assert len(errs) == n_missed + n_fp
    assert sum(e["type"] != "L8" for e in errs) == n_missed           # mỗi vật sót đúng một lỗi
    hi = int((P["conf"] >= 0.25).sum())
    explained = sum(e["type"] in ("L1", "L2") for e in errs)
    assert n_fp == hi - n_tp - explained                               # mỗi hộp sai đúng một lần


def test_tc12c_classify_model_hoan_hao_khong_co_loi(write_profile, gt_factory, pred_factory):
    write_profile([profile_row("a.jpg")])
    gt = gt_factory(["a.jpg"], [(0, CAR, 0, 0, 100, 100), (0, PED, 200, 0, 240, 80)])
    P = pred_factory(["a.jpg"], [(0, CAR, 0.9, 0, 0, 100, 100), (0, PED, 0.8, 200, 0, 240, 80)])
    errs, n_obj, n_tp = ER.classify(P, gt)
    assert errs == [] and n_tp == 2


def _errs(spec):
    """spec: {(type, group): count} -> list lỗi giả."""
    return [{"type": t, "group": g} for (t, g), n in spec.items() for _ in range(n)]


SPEC = {("L1", "xe lớn"): 40, ("L2", "car"): 120, ("L7", "pedestrian"): 5, ("L8", "car"): 50,
        ("L8", "traffic sign"): 300, ("L4", "pedestrian"): 60}
N_OBJ = Counter({"xe lớn": 100, "car": 1000, "pedestrian": 200, "traffic sign": 400})


def test_tc13_rank_v1_diem_uu_tien_la_tich_4_muc():
    units, chosen = ER.rank(_errs(SPEC), N_OBJ, None, need_per_weakness=30)
    for u in units:
        assert u["priority"] == u["impact"] * u["fixable"] * u["supply"] * u["safety"]
        assert (u["impact"] == 0) == (u["excess"] <= 0)
        assert u["fixable"] == C.CFG["errors"]["fixable"][u["type"]]
        assert u["safety"] == C.CFG["errors"]["safety"][u["group"]]
    assert len(chosen) == C.CFG["loop"]["n_weaknesses"] == 2
    assert len({u["key"] for u in chosen}) == 2
    assert chosen[0]["priority"] >= chosen[1]["priority"] > 0
    assert [u["priority"] for u in units] == sorted((u["priority"] for u in units), reverse=True)


def test_tc14_rank_v2_dieu_kien_loai_co_ban():
    units, cands, min_err = ER.rank_v2(_errs(SPEC), N_OBJ, None, need_per_weakness=30, scale=1)
    assert min_err == 10
    pos = sum(max(u["excess"], 0) for u in units)
    assert sum(u["impact"] for u in units) == pytest.approx(100.0)
    for u in units:
        assert ("ít lỗi" in u["excluded"]) == (u["count"] < 10)
        assert ("không vượt mức chung" in u["excluded"]) == (u["excess"] <= 0)
        assert u["impact"] == pytest.approx(100 * max(u["excess"], 0) / pos)
        if u["excluded"]:
            assert u["priority"] == 0
        else:
            assert u["priority"] == pytest.approx(u["impact"] * u["fixable"] * u["safety"])
    assert next(u for u in units if u["type"] == "L7")["excluded"].startswith("ít lỗi")
    assert all(u["priority"] > 0 for u in cands) and len(cands) <= 3
    assert next(u for u in units if u["type"] == "L4")["note"]           # vật nhỏ được ghi chú


def test_tc14b_rank_v2_loai_khi_pool_thieu_anh(write_profile):
    names = [f"p{i}.jpg" for i in range(30)]
    write_profile([profile_row(n) for n in names])
    box = lambda c: np.array([[0, 0, 50, 50, 0.9, c]], np.float32)
    pool = {n: {"o": box(CAR) if i >= 3 else box(TRUCK), "f": np.zeros((0, 6), np.float32)}
            for i, n in enumerate(names)}                                  # 3 ảnh có xe lớn, 27 ảnh có car
    units, _, _ = ER.rank_v2(_errs(SPEC), N_OBJ, pool, need_per_weakness=5, scale=1)
    u_big = next(u for u in units if u["group"] == "xe lớn")
    u_car = next(u for u in units if (u["type"], u["group"]) == ("L2", "car"))
    assert u_big["pool_candidates"] == 3 and "pool thiếu ảnh" in u_big["excluded"]
    assert u_car["pool_candidates"] == 27 and "pool thiếu ảnh" not in u_car["excluded"]


@pytest.mark.parametrize("counts,loai", [([100, 99, 98], True), ([100, 90, 80], False)])
def test_tc15_quy_tac_tu_loai_sau_2_vong_khong_giam_5pct(counts, loai):
    hist = {("L2", "car"): {"rounds": [1, 2], "counts": counts}}
    units, _, _ = ER.rank_v2(_errs(SPEC), N_OBJ, None, 30, 1, hist, {}, r=3)
    u = next(u for u in units if (u["type"], u["group"]) == ("L2", "car"))
    assert ("đã nhắm 2 vòng" in u["excluded"]) == loai


@pytest.mark.parametrize("hit,counts,loai", [(1.2, [40, 41], True), (2.0, [40, 41], False), (1.2, [40, 30], False)])
def test_tc15b_quy_tac_loai_khi_vong_truoc_chon_khong_trung(hit, counts, loai):
    hist = {("L1", "xe lớn"): {"rounds": [1], "counts": counts}}
    units, _, _ = ER.rank_v2(_errs(SPEC), N_OBJ, None, 30, 1, hist, {("L1", "xe lớn"): hit}, r=2)
    u = next(u for u in units if (u["type"], u["group"]) == ("L1", "xe lớn"))
    assert ("không trúng" in u["excluded"]) == loai


def _unit(t, g, prio):
    return {"type": t, "group": g, "priority": prio, "excess": prio, "count": 100, "rate": 0.1, "impact": prio,
            "fixable": 1, "safety": 1, "pool_candidates": 999, "history": [], "rounds_targeted": [],
            "note": "", "excluded": ""}


UNITS = [_unit("L3", "traffic sign", 50), _unit("L4", "pedestrian", 40), _unit("L2", "traffic sign", 35),
         _unit("L5", "car", 30)]


def test_tc16_de_xuat_khac_nhom_lop_toi_da_1_vat_nho(root):
    ctx = C.Ctx(1, "test")
    dx = LP.de_xuat(ctx, 1, [dict(u) for u in UNITS], {}, ["m0"])
    # L4×pedestrian bị bỏ (đã có L3), L2×traffic sign bị bỏ (trùng nhóm) → lấy L5×car
    assert dx["chot"] == [["L3", "traffic sign"], ["L5", "car"]]
    assert (ctx.out / "LY_DO_CHOT_VONG_1.md").exists()


def test_tc16b_de_xuat_nhan_1_5_cho_nhom_tut_recall(root):
    ctx = C.Ctx(1, "test")
    pt = {("Nhóm pedestrian: vật", "m0", "recall"): 0.50, ("Nhóm pedestrian: vật", "m2_r1", "recall"): 0.48}
    dx = LP.de_xuat(ctx, 2, [dict(u) for u in UNITS], pt, ["m0", "m2_r1"])
    assert "pedestrian" in dx["tut"]
    # L4×pedestrian: 40 × 1,5 = 60 > 50 → lên đầu; L3 bị bỏ vì đã có 1 vật nhỏ; L2×traffic sign vào thứ hai
    assert dx["chot"] == [["L4", "pedestrian"], ["L2", "traffic sign"]]
