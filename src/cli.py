"""Dòng lệnh của pipeline: M2 chốt điểm yếu mỗi vòng sau phiếu phân tích, M1 tự chọn như v1.

  python src/cli.py m0 --scale 10 --workers 8                 → train M0 (bỏ qua nếu đã có)
  python src/cli.py phan-tich --round 1                       → PHAN_TICH_VONG_1.md + LY_DO_CHOT_VONG_1.md (đề xuất)
  python src/cli.py chay --round 1 --tu-chot                  → M2 theo đề xuất của nhóm + M1 tự động
  python src/cli.py chay --round 1 --m2 "L1:xe lớn" "L5:pedestrian"   → M2 theo điểm yếu người chốt + M1
                                                    [--only m1|m2]    → chỉ chạy một nhánh
  python src/cli.py tat-ca --scale 10 --workers 8             → M0 → 3 vòng (phân tích → Nhóm chốt → M2 → M1)
                                                                        → chấm cuối → gói kết quả   (bí danh: tu-dong)
  python src/cli.py cuoi                                      → chấm cuối trên val → KET_QUA.md + gói kết quả
Bước nào đã xong thì tự bỏ qua, nên bị ngắt chỉ cần chạy lại đúng lệnh đó.
  python src/cli.py dong-goi                                  → gói code + dữ liệu mang lên GPU thuê
--scale 1 (chạy thử, mặc định) hoặc 10 (chạy chính thức). --variant v2<tên> ghi kết quả ra thư mục riêng.
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import Ctx, CFG
import loop as LP
import report as RP

HOW_NHOM = "Nhóm chốt"


def weak_da_chon(ctx, r):
    """Điểm yếu M2 đã dùng để chọn ảnh vòng r (khi bị ngắt lúc đang train), chưa chọn thì None."""
    d = LP.round_dir(ctx, "m2", r)
    if not (d / "selected.txt").exists():
        return None
    j = json.loads((d / "selection.json").read_text(encoding="utf-8"))
    return [(u["type"], u["group"]) for u in j["weaknesses"]]


def de_xuat(ctx, r):
    """Đề xuất của nhóm cho vòng r; chạy phan_tich nếu chưa có."""
    w = LP.de_xuat_da_luu(ctx, r)
    if w is None:
        LP.phan_tich(ctx, r)
        w = LP.de_xuat_da_luu(ctx, r)
    ctx.log(f"\n### Vòng {r} · M2 · Nhóm chốt: " + "; ".join(f"{t} × {g}" for t, g in w)
            + f" (lý do: LY_DO_CHOT_VONG_{r}.md)")
    return w


def chay(ctx, r, weak, workers, how, only=None):
    if only != "m1":
        LP.run_round(ctx, "m2", r, weak, workers, how=how)
    if only != "m2":
        LP.run_round(ctx, "m1", r, None, workers)


def tat_ca(ctx, workers, pack=True):
    LP.train_m0(ctx, workers)
    for r in range(1, CFG["loop"]["rounds"] + 1):
        if (ctx.runs / f"m2_r{r}" / "DONE").exists() and (ctx.runs / f"m1_r{r}" / "DONE").exists():
            print(f"Vòng {r} đã xong, bỏ qua.")
            continue
        weak = weak_da_chon(ctx, r) or de_xuat(ctx, r)
        chay(ctx, r, weak, workers, HOW_NHOM)
    f = RP.final(ctx)
    if pack:
        import pack as PK
        PK.results(ctx)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["m0", "phan-tich", "chay", "tat-ca", "tu-dong", "cuoi", "dong-goi"])
    ap.add_argument("--round", type=int)
    ap.add_argument("--m2", nargs="*", default=[], help='điểm yếu M2 người chốt, dạng "L1:xe lớn"')
    ap.add_argument("--tu-chot", action="store_true", help="M2 dùng đề xuất của nhóm (LY_DO_CHOT_VONG_<r>.md)")
    ap.add_argument("--only", choices=["m1", "m2"], help="chỉ chạy một nhánh")
    ap.add_argument("--scale", type=int, default=1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--variant", default="v2")
    ap.add_argument("--no-pack", action="store_true")
    a = ap.parse_args()
    assert a.variant.startswith("v2"), "variant phải bắt đầu bằng v2"
    if a.cmd == "dong-goi":
        import pack as PK
        PK.data()
        return
    ctx = Ctx(a.scale, a.variant)
    if a.cmd in ("tat-ca", "tu-dong"):
        tat_ca(ctx, a.workers, pack=not a.no_pack)
        return
    if a.cmd == "m0":
        LP.train_m0(ctx, a.workers)
        return
    assert Path(ctx.m0()).exists(), f"chưa có M0: {ctx.m0()}"
    if a.cmd == "phan-tich":
        LP.phan_tich(ctx, a.round)
    elif a.cmd == "chay":
        assert a.round, "cần --round"
        weak, how = None, None
        if a.only != "m1":
            weak = weak_da_chon(ctx, a.round)
            if weak:
                print("Vòng này đã chọn ảnh M2 với:", weak)
            elif a.tu_chot:
                weak, how = de_xuat(ctx, a.round), HOW_NHOM
            else:
                weak, how = [tuple(x.split(":", 1)) for x in a.m2], "người chốt"
                assert len(weak) == 2, 'cần đúng 2 điểm yếu: --m2 "L1:xe lớn" "L5:pedestrian", hoặc --tu-chot'
        chay(ctx, a.round, weak, a.workers, how, a.only)
        print(f"XONG vòng {a.round}. Tiếp: phan-tich --round {a.round + 1}")
    else:
        RP.final(ctx)
        if not a.no_pack:
            import pack as PK
            PK.results(ctx)


if __name__ == "__main__":
    main()
