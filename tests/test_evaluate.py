"""TC-17 … TC-20: ghép dự đoán với nhãn, AP 101 điểm, chấm có bootstrap (evaluate.py)."""
import numpy as np
import pytest

import common as C
import evaluate as EV
from conftest import profile_row

CAR, PED = 2, 0


def test_tc17_match_tham_lam_theo_conf_moi_vat_mot_lan(gt_factory, pred_factory):
    gt = gt_factory(["a"], [(0, CAR, 0, 0, 100, 100)])
    P = pred_factory(["a"], [(0, CAR, 0.6, 0, 0, 100, 100), (0, CAR, 0.9, 0, 0, 100, 95)])
    tp, gconf = EV.match(P, gt)
    assert tp.tolist() == [False, True]          # hộp conf cao hơn khớp trước, hộp còn lại thành báo trùng
    assert gconf[0] == pytest.approx(0.9)


def test_tc17b_match_sai_lop_iou_thap_khac_anh_deu_khong_khop(gt_factory, pred_factory):
    gt = gt_factory(["a", "b"], [(0, CAR, 0, 0, 100, 100), (1, PED, 0, 0, 50, 100)])
    P = pred_factory(["a", "b"], [
        (0, PED, 0.9, 0, 0, 100, 100),           # sai lớp
        (0, CAR, 0.9, 0, 0, 100, 40),            # đúng lớp, IoU 0,4 < 0,5
        (1, CAR, 0.9, 0, 0, 100, 100),           # vật CAR nằm ở ảnh a, không phải b
        (1, PED, 0.9, 0, 0, 50, 70),             # IoU 0,7 → khớp
    ])
    tp, gconf = EV.match(P, gt)
    assert tp.tolist() == [False, False, False, True]
    assert gconf.tolist() == pytest.approx([-1.0, 0.9])


def test_tc17c_match_loc_theo_conf_min(gt_factory, pred_factory):
    gt = gt_factory(["a"], [(0, CAR, 0, 0, 100, 100)])
    P = pred_factory(["a"], [(0, CAR, 0.2, 0, 0, 100, 100)])
    assert EV.match(P, gt)[0].tolist() == [True]
    assert EV.match(P, gt, conf_min=0.25)[0].tolist() == [False]


def _ap_from_ranking(tp_in_order, npos):
    tp = np.array(tp_in_order, float)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    return EV.ap101(ctp / npos, ctp / (ctp + cfp))


# AP tối đa là 0,995 chứ không phải 1: điểm (recall 1, precision 0) được thêm vào cuối nên đoạn nội suy
# cuối cùng (rộng 0,01) chỉ tính một nửa. Ultralytics cũng tính như vậy, và mọi model bị trừ như nhau.
AP_MAX = 0.995


def test_tc18_ap101_ca_biet_truoc():
    assert _ap_from_ranking([1, 1, 1, 1], 4) == pytest.approx(AP_MAX, abs=1e-6)       # hoàn hảo
    good = _ap_from_ranking([1, 1, 0, 0], 2)                                          # đúng xếp trước sai
    bad = _ap_from_ranking([0, 0, 1, 1], 2)                                           # sai xếp trước đúng
    assert good == pytest.approx(AP_MAX, abs=1e-6)
    assert 0 < bad < good
    half = _ap_from_ranking([1, 1], 4)                                               # chỉ tìm được nửa số vật
    assert 0.5 <= half < AP_MAX
    for ap in (good, bad, half):
        assert 0.0 <= ap <= 1.0


def _scene(n_img, n_car, miss_every=0):
    """n_img ảnh, mỗi ảnh n_car ô tô + 1 người; model bỏ sót mỗi ô tô thứ miss_every (0 = không sót)."""
    names = [f"s{i:03d}.jpg" for i in range(n_img)]
    objs, preds = [], []
    k = 0
    for i in range(n_img):
        for j in range(n_car):
            box = (j * 120, 0, j * 120 + 100, 80)
            objs.append((i, CAR) + box)
            k += 1
            if not (miss_every and k % miss_every == 0):
                preds.append((i, CAR, 0.9) + box)
        objs.append((i, PED, 1000, 300, 1040, 400))
        preds.append((i, PED, 0.8, 1000, 300, 1040, 400))
    return names, objs, preds


def test_tc19_scorer_model_hoan_hao_va_trong_so_bootstrap(gt_factory, pred_factory, write_profile):
    names, objs, preds = _scene(20, 3)
    gt, P = gt_factory(names, objs), pred_factory(names, preds)
    tp, gconf = EV.match(P, gt)
    sc = EV.Scorer(P, gt, tp, gconf, "ảnh", np.ones(len(names), bool))
    r = sc(np.ones(len(names)))
    assert r == pytest.approx({"recall": 1.0, "precision": 1.0, "mAP50": AP_MAX}, abs=1e-6)
    w = np.bincount(np.random.default_rng(0).integers(0, 20, 20), minlength=20).astype(float)
    assert sc(w)["mAP50"] == pytest.approx(AP_MAX, abs=1e-6)     # lấy mẫu lại ảnh không làm đổi model hoàn hảo


def test_tc19b_scorer_recall_cap_vat(gt_factory, pred_factory):
    names, objs, preds = _scene(10, 4, miss_every=4)          # sót 1/4 số ô tô
    gt, P = gt_factory(names, objs), pred_factory(names, preds)
    tp, gconf = EV.match(P, gt)
    sc = EV.Scorer(P, gt, tp, gconf, "vật", gt["cls"] == CAR)
    assert sc(np.ones(10))["recall"] == pytest.approx(0.75)


@pytest.fixture
def e2e_eval(write_profile, gt_factory, pred_factory):
    """Một tập test giả 60 ảnh, hai model: 'tot' (hoàn hảo) và 'kem' (sót 1/3 số ô tô)."""
    names, objs, preds_good = _scene(60, 3)
    _, _, preds_bad = _scene(60, 3, miss_every=3)
    write_profile([profile_row(n, timeofday="night" if i % 3 == 0 else "daytime") for i, n in enumerate(names)])
    C.save_pkl(gt_factory(names, objs), C.DS / "meta" / "gt_test.pkl.gz")
    C.write_list(C.DS / "x1_test.txt", [f"./images/train/t/{n}" for n in names])
    ctx = C.Ctx(1, "e2e")
    for nm, pr in (("tot", preds_good), ("kem", preds_bad)):
        C.save_pkl(pred_factory(names, pr), EV.pred_file(ctx, nm, "test"))
    return ctx


def test_tc20_report_bootstrap_phat_hien_chenh_lech_co_y_nghia(e2e_eval):
    ctx = e2e_eval
    res = EV.report(ctx, "test", ["tot", "kem"], ref="tot", boot=200, tag="e2e")
    rec = res[("Tổng thể", "kem", "recall")]
    assert res[("Tổng thể", "tot", "recall")]["value"] == pytest.approx(1.0)
    assert rec["value"] == pytest.approx(180 / 240)            # 60 ô tô bị sót trên 240 vật
    assert rec["diff"] < 0 and rec["dhi"] < 0                   # khoảng tin cậy chênh lệch không chứa 0
    assert rec["lo"] <= rec["value"] <= rec["hi"]
    md = (ctx.out / "cham_test_e2e.md").read_text(encoding="utf-8")
    assert "*)" in md                                            # bảng đánh dấu chênh lệch có ý nghĩa


def test_tc20b_report_tat_dinh_cung_seed(e2e_eval):
    ctx = e2e_eval
    a = EV.report(ctx, "test", ["tot", "kem"], ref="tot", boot=50, tag="a", seed=7)
    b = EV.report(ctx, "test", ["tot", "kem"], ref="tot", boot=50, tag="b", seed=7)
    k = ("Tổng thể", "kem", "mAP50")
    assert (a[k]["lo"], a[k]["hi"]) == (b[k]["lo"], b[k]["hi"])
