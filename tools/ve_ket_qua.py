"""Vẽ 5 biểu đồ trong results/chinh-thuc/bieu_do/. Số liệu chép từ KET_QUA.md và NHAT_KY.md cùng thư mục, đã đối chiếu.
  python tools/ve_ket_qua.py results/chinh-thuc/bieu_do"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "bieu_do"); OUT.mkdir(parents=True, exist_ok=True)
C_M2, C_M1, C_M0 = "#257de0", "#f47230", "#8a8a8a"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TXT2, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})
R = [0, 1, 2, 3]
# mAP50 theo vòng (vòng 0 = M0)
MAP = {"test (Ultralytics, chọn checkpoint)": ([42.6, 43.3, 43.3, 43.6], [42.6, 43.2, 42.9, 43.3]),
       "val 1.000 ảnh (niêm phong)": ([50.0, 50.4, 50.2, 51.1], [50.0, 50.1, 48.6, 49.3]),
       "val_full 10.000 ảnh": ([48.8, 49.2, 49.2, 49.5], [48.8, 48.8, 48.3, 49.2])}


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig)


def lines(ax, m2, m1, ylab):
    ax.plot(R, m2, color=C_M2, lw=2, marker="o", ms=6, mec="white", mew=1.5, label="M2 (Nhóm chốt + ôn ảnh cũ)")
    ax.plot(R, m1, color=C_M1, lw=2, marker="o", ms=6, mec="white", mew=1.5, label="M1 (tự động, chỉ ảnh mới)")
    ax.axhline(m2[0], color=C_M0, lw=1, ls="--")
    ax.text(3.08, m2[-1], f"{m2[-1]:.1f}", color=TXT, va="center", fontsize=9)
    ax.text(3.08, m1[-1], f"{m1[-1]:.1f}", color=TXT, va="center", fontsize=9)
    ax.set_xticks(R, ["M0", "vòng 1", "vòng 2", "vòng 3"]); ax.set_ylabel(ylab); ax.set_xlim(-0.2, 3.4)


# 1. mAP50 qua vòng
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, (t, (m2, m1)) in zip(axs, MAP.items()):
    lines(ax, m2, m1, "mAP50 (%)"); ax.set_title(t, color=TXT, fontsize=10, loc="left")
axs[0].legend(frameon=False, loc="upper left", fontsize=8.5)
fig.suptitle("mAP50 qua các vòng · đường gạch = M0", x=0.01, y=1.04, ha="left", color=TXT, fontsize=12)
save(fig, "1_map50_qua_vong.png")

# 2. Precision / Recall @0,25 trên val_full
P = ([69.1, 68.8, 68.7, 69.2], [69.1, 69.5, 69.6, 70.0])
Rc = ([63.5, 64.1, 64.2, 64.0], [63.5, 63.1, 63.1, 63.0])
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
lines(axs[0], *P, "Precision@0,25 (%)"); axs[0].set_title("Precision@0,25 · val_full", color=TXT, fontsize=10, loc="left")
lines(axs[1], *Rc, "Recall@0,25 (%)"); axs[1].set_title("Recall@0,25 · val_full", color=TXT, fontsize=10, loc="left")
axs[0].legend(frameon=False, loc="lower left", fontsize=8.5)
fig.suptitle("M2 đổi precision lấy recall, M1 ngược lại", x=0.01, y=1.04, ha="left", color=TXT, fontsize=12)
save(fig, "2_precision_recall.png")


def dbars(ax, labels, d2, d1, xlab, star2=(), star1=()):
    import numpy as np
    y = np.arange(len(labels)); h = 0.36
    ax.barh(y - h / 2 - 0.01, d2, h, color=C_M2, label="M2 r3 − M0", edgecolor="white", linewidth=1)
    ax.barh(y + h / 2 + 0.01, d1, h, color=C_M1, label="M1 r3 − M0", edgecolor="white", linewidth=1)
    for i, (a, b) in enumerate(zip(d2, d1)):
        for v, off, s in ((a, -h / 2, i in star2), (b, h / 2, i in star1)):
            ax.text(v + (0.05 if v >= 0 else -0.05), i + off, f"{v:+.1f}{'*' if s else ''}", va="center",
                    ha="left" if v >= 0 else "right", fontsize=8, color=TXT)
    ax.axvline(0, color="#999999", lw=1); ax.set_yticks(y, labels); ax.invert_yaxis(); ax.set_xlabel(xlab)
    ax.grid(axis="y", visible=False)


# 3. AP50 theo nhóm (val_full), chênh so với M0
G = ["pedestrian", "lớp yếu", "car", "xe lớn", "traffic light", "traffic sign"]
M0g = [55.8, 31.3, 76.3, 46.9, 58.1, 60.9]
d2 = [0.9, 0.8, 0.3, 1.1, 0.3, 0.6]; d1 = [0.3, 0.6, 0.1, 0.4, 0.4, 0.4]
fig, ax = plt.subplots(figsize=(8, 4.2))
dbars(ax, [f"{g} (M0 {v:.1f})" for g, v in zip(G, M0g)], d2, d1, "AP50 chênh so với M0 (điểm %)", star2={0, 2, 3, 5}, star1={2, 4, 5})
ax.set_xlim(-0.6, 1.6); ax.legend(frameon=False, loc="lower right", fontsize=8.5)
ax.set_title("AP50 theo nhóm lớp · val_full 10.000 ảnh · * = KTC 95% không chứa 0", color=TXT, fontsize=11, loc="left")
save(fig, "3_ap_theo_nhom.png")

# 4. Tám loại lỗi (val_full), % thay đổi so với M0
E = ["L1 Nhận nhầm lớp", "L2 Hộp lệch", "L3 Sót rất nhỏ", "L4 Sót nhỏ", "L5 Sót bị che", "L6 Sót điều kiện khó",
     "L7 Sót vật rõ", "L8 Báo vật không có"]
m0 = [2522, 20179, 18051, 17761, 6848, 1364, 982, 37910]
m2 = [2462, 20213, 18274, 17102, 6572, 1234, 956, 38101]
m1 = [2444, 20181, 18599, 17976, 7012, 1384, 1023, 35562]
p2 = [100 * (b - a) / a for a, b in zip(m0, m2)]; p1 = [100 * (b - a) / a for a, b in zip(m0, m1)]
fig, ax = plt.subplots(figsize=(8, 4.6))
dbars(ax, [f"{e} ({v:,})".replace(",", ".") for e, v in zip(E, m0)], p2, p1, "Số lỗi thay đổi so với M0 (%) · âm = ít lỗi hơn")
ax.set_xlim(-11, 6); ax.legend(frameon=False, loc="lower left", fontsize=8.5)
ax.set_title("Tám loại lỗi · val_full · conf ≥ 0,25 · (số lỗi của M0)", color=TXT, fontsize=11, loc="left")
save(fig, "4_tam_loai_loi.png")

# 5. Hệ số trúng
import numpy as np
lab = ["V1 · L1×xe lớn", "V1 · L2×car", "V2 · L2×car", "V2 · L1×xe lớn", "V3 · L4×pedestrian", "V3 · L5×xe lớn"]
h2 = [2.3, 2.7, 2.2, 2.0, 3.0, 2.7]
lab1 = ["V1 · L1×xe lớn", "V1 · L2×car", "V2 · L1×xe lớn", "V2 · L2×car", "V3 · L1×xe lớn", "V3 · L2×car"]
h1 = [2.6, 2.8, 2.1, 2.1, 1.9, 2.0]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, l, h, c, t in ((axs[0], lab, h2, C_M2, "M2 · điểm yếu Nhóm chốt"), (axs[1], lab1, h1, C_M1, "M1 · điểm yếu tự động")):
    x = np.arange(len(l)); ax.bar(x, h, 0.6, color=c, edgecolor="white")
    for i, v in enumerate(h): ax.text(i, v + 0.05, f"×{v:.1f}", ha="center", fontsize=8.5, color=TXT)
    ax.axhline(1.5, color="#999999", lw=1, ls="--"); ax.axhline(1.0, color="#cccccc", lw=1, ls=":")
    ax.set_xticks(x, l, rotation=30, ha="right", fontsize=8.5); ax.set_title(t, color=TXT, fontsize=10, loc="left")
    ax.grid(axis="x", visible=False)
axs[0].set_ylabel("Hệ số trúng (×)")
fig.suptitle("Hệ số trúng của phần ảnh nhắm điểm yếu (300 ảnh mỗi phần) · gạch = ngưỡng trúng ×1,5 · chấm = chọn bừa ×1", x=0.01, y=1.03, ha="left", color=TXT, fontsize=12)
save(fig, "5_he_so_trung.png")
print("xong", sorted(p.name for p in OUT.glob("*.png")))
