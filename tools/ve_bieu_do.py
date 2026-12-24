import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, sys, pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
OUT=sys.argv[1]; RUNS=sys.argv[2]
B,O,G,TX,T2="#257de0","#f47230","#9c9c9c","#1f1f1f","#6b6b6b"
GR="#2e9e5b"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.edgecolor":"#cccccc","axes.labelcolor":T2,
 "xtick.color":T2,"ytick.color":T2,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":"#eeeeee","axes.axisbelow":True})
R=["M0","Vòng 1","Vòng 2","Vòng 3"]; x=np.arange(4)
def save(f,n): f.savefig(f"{OUT}/{n}",dpi=150,bbox_inches="tight"); plt.close(f)
def title(ax,t): ax.set_title(t,color=TX,loc="left",fontsize=12)

# ---------- diagram helpers
def box(ax,x,y,w,h,txt,fc,ec,fs=10,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.08",fc=fc,ec=ec,lw=1.5))
    ax.text(x+w/2,y+h/2,txt,ha="center",va="center",fontsize=fs,color=TX,fontweight="bold" if bold else "normal",linespacing=1.5)
def arr(ax,x1,y1,x2,y2,c="#888888",rad=0.0,lw=1.6):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=14,color=c,lw=lw,connectionstyle=f"arc3,rad={rad}"))
def canvas(w,h):
    f,ax=plt.subplots(figsize=(w,h)); ax.set_xlim(0,w); ax.set_ylim(0,h); ax.axis("off"); return f,ax
LB,LO,LG,LGR,LGY=("#e6f0fc","#fdeee4","#eef7f0","#e3f4ea","#f1f1f1")

# 1 pipeline
f,ax=canvas(14,3.6)
ax.text(0.2,3.3,"Quy trình đợt cuối · 5 bước",fontsize=14,fontweight="bold",color=TX)
steps=[("Bước 1\nChia tập theo tầng\ntrain · test · val · pool\n(7 : 3 : 1 : 10)",LGY,"#888888"),
       ("Bước 2\nTrain M0\n+ phân loại lỗi\nthành 8 loại",LGY,"#888888"),
       ("Bước 3\nChạy thử\nquy mô nhỏ\n→ sửa công thức",LO,O),
       ("Bước 4\nVòng lặp 3 vòng\nM2 (đề xuất)\nsong song M1 (cơ bản)",LB,B),
       ("Bước 5\nChấm cuối\ntrên val niêm phong\n1.000 + 10.000 ảnh",LGR,GR)]
w=2.35; gap=0.38; x0=0.2
for i,(t,fc,ec) in enumerate(steps):
    xx=x0+i*(w+gap); box(ax,xx,0.5,w,2.3,t,fc,ec,fs=10)
    if i<4: arr(ax,xx+w+0.02,1.65,xx+w+gap-0.02,1.65)
save(f,"so_do_pipeline.png")

# 2 split
f,ax=canvas(13,5.2)
ax.text(0.2,4.85,"Chia tập: 27 tầng (thời điểm × thời tiết × mật độ), mỗi tầng lấy n_s = N × K_s / K ảnh",fontsize=13,fontweight="bold",color=TX)
box(ax,0.3,2.55,3.2,1.6,"Kho train BDD100K\n69.863 ảnh có nhãn",LGY,"#888888",fs=11,bold=True)
box(ax,0.3,0.45,3.2,1.4,"Kho val BDD100K\n10.000 ảnh có nhãn",LGY,"#888888",fs=11,bold=True)
tg=[("train · 7.000 ảnh\ntrain M0, là \"ảnh cũ\" để ôn",LB,B,3.75),
    ("test · 3.000 ảnh\nchọn checkpoint, tìm lỗi mỗi vòng",LO,O,2.95),
    ("pool · 10.000 ảnh\nnhãn bị giấu, chỉ mở khi được chọn",LGY,"#888888",2.15)]
for t,fc,ec,y in tg:
    box(ax,5.0,y,4.6,0.68,t,fc,ec,fs=10); arr(ax,3.55,3.35,4.95,y+0.34)
box(ax,5.0,0.8,4.6,0.68,"val · 1.000 ảnh (niêm phong)\nchỉ dùng để chấm cuối",LGR,GR,fs=10); arr(ax,3.55,1.15,4.95,1.14)
box(ax,5.0,0.08,4.6,0.6,"val đầy đủ · 10.000 ảnh (bảng phụ)",LGR,GR,fs=10); arr(ax,3.55,0.9,4.95,0.3)
ax.text(10.0,3.0,"Không trùng ảnh giữa các tập.\nMọi tập có tỉ lệ đêm, thời tiết xấu,\nảnh đông khớp kho tới ~0,1 điểm %.\n\nTập dùng để quyết định (test)\nkhác tập chấm điểm cuối (val).",fontsize=10,color=T2,va="center",linespacing=1.5)
save(f,"so_do_chia_tap.png")

# 3 loop
f,ax=canvas(14,6.0)
ax.text(0.2,5.65,"Bước 4 · Một vòng lặp (3 vòng), M2 và M1 chạy song song, mỗi nhánh dùng model của chính nó",fontsize=13,fontweight="bold",color=TX)
box(ax,0.3,3.4,2.4,1.4,"Model vòng trước\n(vòng 1: M0)",LB,B,fs=11,bold=True)
box(ax,3.2,3.4,2.9,1.4,"① Phiếu phân tích\ntrên test: 8 loại lỗi\n× 6 nhóm lớp, xếp ưu tiên",LGY,"#888888",fs=10)
box(ax,6.6,3.4,2.9,1.4,"② Chốt 2 điểm yếu\nM2: nhóm chốt theo quy tắc\nM1: tự động lấy top 2",LGY,"#888888",fs=10)
box(ax,10.0,3.4,3.6,1.4,"③ Chọn 1.000 ảnh từ pool\nKHÔNG nhìn nhãn\n600 điểm yếu · 300 bất định\n· 100 ngẫu nhiên",LO,O,fs=10)
box(ax,10.0,1.0,3.6,1.5,"④ Mở nhãn 1.000 ảnh\n(như thuê gán nhãn)\n+ đo hệ số trúng",LO,O,fs=10)
box(ax,4.6,0.7,4.6,2.1,"⑤ Fine-tune 12 epoch\nM2: 1.000 mới + 1.500 cũ (40% / 60%)\nM1: chỉ 1.000 ảnh mới\nlr nhỏ, warmup 2, khóa 10 lớp đầu",LB,B,fs=10)
box(ax,0.3,0.9,3.3,1.7,"⑥ Chọn checkpoint\ntrên test\n→ model vòng này",LGR,GR,fs=10)
arr(ax,2.72,4.1,3.18,4.1); arr(ax,6.12,4.1,6.58,4.1); arr(ax,9.52,4.1,9.98,4.1)
arr(ax,11.8,3.38,11.8,2.52); arr(ax,9.98,1.75,9.22,1.75); arr(ax,4.58,1.75,3.62,1.75)
arr(ax,1.5,2.62,1.5,3.38,c=B)
ax.text(1.62,2.95,"vòng sau",color=B,fontsize=10)
save(f,"so_do_vong_lap.png")

# 4 selection funnel
f,ax=canvas(13,4.6)
ax.text(0.2,4.25,"Công thức chọn 1.000 ảnh mỗi vòng (chỉ dùng dự đoán của model, không nhìn nhãn)",fontsize=13,fontweight="bold",color=TX)
box(ax,0.2,1.4,2.3,1.6,"Pool còn lại\n(10.000 ảnh\nlúc đầu)",LGY,"#888888",fs=10,bold=True)
parts=[("Điểm yếu 1 · 300 ảnh\nđiểm riêng theo loại lỗi",LO,O,3.0),("Điểm yếu 2 · 300 ảnh\nđiểm riêng theo loại lỗi",LO,O,2.05),
       ("Bất định · 300 ảnh\nentropy + lệch khi lật ảnh",LB,B,1.1),("Ngẫu nhiên · 100 ảnh",LGY,"#888888",0.25)]
for t,fc,ec,y in parts:
    box(ax,3.3,y,3.6,0.75,t,fc,ec,fs=9.5); arr(ax,2.55,2.2,3.25,y+0.37)
box(ax,7.7,1.1,2.4,2.2,"Lấy dư ×4 ứng viên\n→ lọc đa dạng\n(k-center)\n→ mỗi tầng ≤ 40%",LGY,"#888888",fs=9.5)
for t,fc,ec,y in parts[:3]: arr(ax,6.95,y+0.37,7.65,2.2)
box(ax,10.9,1.5,1.9,1.4,"1.000 ảnh\nmở nhãn",LGR,GR,fs=11,bold=True)
arr(ax,10.15,2.2,10.85,2.2); arr(ax,6.95,0.62,10.85,1.7,rad=0.15)
save(f,"so_do_chon_anh.png")

# 5 M0 learning curve
d=pd.read_csv(f"{RUNS}/chinh-thuc/m0/results.csv"); d.columns=[c.strip() for c in d.columns]
f,ax=plt.subplots(figsize=(9,3.8))
ax.plot(d["epoch"],d["metrics/mAP50(B)"]*100,color=G,lw=2,label="mAP50")
ax.plot(d["epoch"],d["metrics/mAP50-95(B)"]*100,color=T2,lw=2,ls="--",label="mAP50-95")
fit=0.1*d["metrics/mAP50(B)"]+0.9*d["metrics/mAP50-95(B)"]; be=int(fit.idxmax()); print("best",d["epoch"][be])

ax.plot(d["epoch"][be],d["metrics/mAP50(B)"][be]*100,"o",color=B,ms=8)
ax.annotate(f"checkpoint được chọn: epoch {int(d['epoch'][be])}, {d['metrics/mAP50(B)'][be]*100:.1f}%",(d["epoch"][be],d["metrics/mAP50(B)"][be]*100),xytext=(-150,-38),textcoords="offset points",color=TX,arrowprops=dict(arrowstyle="-",color=T2))
ax.set_xlabel("epoch"); ax.set_ylabel("%"); title(ax,"M0 trên test qua 60 epoch (cách chấm của Ultralytics, 10 lớp)")
ax.legend(frameon=False,loc="lower right"); save(f,"m0_duong_hoc.png")

# 6 M0 error types
L=["L8 Báo vật không có","L2 Hộp lệch","L3 Sót vì rất nhỏ (<16 px)","L4 Sót vì nhỏ (16–32 px)","L5 Sót vì bị che / cắt mép","L1 Nhận nhầm lớp","L6 Sót vì điều kiện khó","L7 Sót vật rõ (thiếu dữ liệu)"]
v=[11114,6131,5576,5199,2052,770,400,265]; tot=sum(v)
f,ax=plt.subplots(figsize=(9,4.0)); y=np.arange(8)[::-1]
bs=ax.barh(y,v,0.62,color=[O if i in (5,) else G for i in range(8)])
cols=[G,G,G,G,G,O,G,G]
for b,c in zip(bs,[ "#9c9c9c"]*8): b.set_color(c)
for yy,val in zip(y,v): ax.text(val+150,yy,f"{val:,}".replace(","," ")+f"  ({val/tot*100:.1f}%)",va="center",fontsize=9,color=TX)
ax.set_yticks(y,L); ax.set_xlim(0,14000); ax.grid(axis="y",visible=False); ax.set_xlabel("số lỗi")
title(ax,"8 loại lỗi của M0 trên test (3.000 ảnh, conf ≥ 0,25)"); save(f,"m0_tam_loai_loi.png")

# 7 heatmap error rate by group
grp=["pedestrian","lớp yếu","car","xe lớn","traffic light","traffic sign"]; nobj=np.array([4101,613,30295,1754,8066,10423])
M=np.array([[50,88,112,397,47,76],[444,35,3878,41,1091,642],[374,44,1729,31,1472,1926],[774,116,2152,145,589,1423],
            [305,138,1074,294,27,214],[96,14,93,10,38,149],[42,12,19,7,46,139]])
rate=M/nobj*100
f,ax=plt.subplots(figsize=(9,4.2))
im=ax.imshow(rate,cmap="Blues",aspect="auto",vmin=0,vmax=25)
for i in range(7):
  for j in range(6): ax.text(j,i,f"{rate[i,j]:.1f}%\n({M[i,j]})",ha="center",va="center",fontsize=8,color="white" if rate[i,j]>14 else TX)
ax.set_xticks(range(6),grp); ax.set_yticks(range(7),["L1 nhầm lớp","L2 hộp lệch","L3 <16 px","L4 16–32 px","L5 che/cắt","L6 đk khó","L7 vật rõ"])
ax.grid(False); [s.set_visible(False) for s in ax.spines.values()]
title(ax,"Tỉ lệ vật bị sót theo loại lỗi × nhóm lớp (M0, test) · % số vật của nhóm")
f.colorbar(im,ax=ax,fraction=0.03,pad=0.02); save(f,"m0_loi_theo_nhom.png")

# 8 small-scale before/after fixes
f,ax=plt.subplots(figsize=(8.5,4.0)); gx=np.arange(2); w=0.25
data=[(45.4,45.4,G,"M0"),(43.3,46.0,O,"M1 vòng 3"),(48.1,49.8,B,"M2 vòng 3")]
for i,(a,b,c,l) in enumerate(data):
    bs=ax.bar(gx+(i-1)*w,[a,b],w-0.03,color=c,label=l)
    for bb,val in zip(bs,[a,b]): ax.text(bb.get_x()+bb.get_width()/2,val+0.25,f"{val:.1f}",ha="center",fontsize=9,color=TX)
ax.set_ylim(40,52); ax.set_xticks(gx,["Phiên bản đầu","Sau khi chỉnh công thức"]); ax.set_ylabel("mAP50 (%)")
title(ax,"Chạy thử quy mô nhỏ: mAP50 trên val 100 ảnh"); ax.legend(frameon=False,fontsize=9,loc="upper left",ncol=3); save(f,"thu_nho_truoc_sau.png")

# 9 mAP across rounds, val 1k & 10k
def lines(ax,m2,m1,t,m0):
    ax.plot(x,m2,"-o",color=B,lw=2,ms=7,label="M2 (60% cũ + 40% mới, nhóm chốt)")
    ax.plot(x,m1,"-o",color=O,lw=2,ms=7,label="M1 (chỉ ảnh mới, tự chọn)")
    ax.axhline(m0,color=G,lw=1,ls="--"); ax.text(0.15,m0,"mức M0",color=T2,va="bottom",fontsize=9)
    for xx,a in zip(x[1:],m2[1:]): ax.annotate(f"{a:.1f}",(xx,a),xytext=(0,7),textcoords="offset points",ha="center",fontsize=9,color=B)
    for xx,a in zip(x[1:],m1[1:]): ax.annotate(f"{a:.1f}",(xx,a),xytext=(0,-15),textcoords="offset points",ha="center",fontsize=9,color=O)
    ax.set_xticks(x,R); title(ax,t)
f,axs=plt.subplots(1,2,figsize=(12,4.3))
lines(axs[0],[50.0,50.4,50.2,51.1],[50.0,50.1,48.6,49.3],"mAP50 trên val (1.000 ảnh, niêm phong)",50.0)
lines(axs[1],[48.8,49.2,49.2,49.5],[48.8,48.8,48.3,49.2],"mAP50 trên val đầy đủ (10.000 ảnh)",48.8)
axs[0].set_ylabel("mAP50 (%)"); axs[0].legend(frameon=False,fontsize=9,loc="lower left")
f.tight_layout(); save(f,"map50_qua_vong.png")

# 10 hit rates
lab=["V1\nL1×xe lớn","V1\nL2×car","V2\nL2×car","V2\nL1×xe lớn","V3\nL4×pedestrian","V3\nL5×xe lớn"]
m2=[2.3,2.7,2.2,2.0,3.0,2.7]; m1lab=["V1\nL1×xe lớn","V1\nL2×car","V2\nL1×xe lớn","V2\nL2×car","V3\nL1×xe lớn","V3\nL2×car"]; m1=[2.6,2.8,2.1,2.1,1.9,2.0]
f,axs=plt.subplots(1,2,figsize=(12,4.0),sharey=True)
for ax,vals,labs,c,t in [(axs[0],m2,lab,B,"M2 (nhóm chốt)"),(axs[1],m1,m1lab,O,"M1 (tự động)")]:
    bs=ax.bar(range(6),vals,0.6,color=c)
    for b,v in zip(bs,vals): ax.text(b.get_x()+b.get_width()/2,v+0.05,f"×{v}",ha="center",fontsize=9,color=TX)
    ax.axhline(1.5,color=T2,ls="--",lw=1)
    ax.axhline(1.0,color=G,lw=1)
    ax.set_xticks(range(6),labs,fontsize=8.5); title(ax,f"Hệ số trúng · {t}")
axs[0].set_ylabel("hệ số trúng"); axs[0].set_ylim(0,3.4); f.text(0.5,-0.04,"Đường đứt = ngưỡng trúng ×1,5 · đường xám liền = chọn bừa (×1)",ha="center",fontsize=9,color=T2); f.tight_layout(); save(f,"he_so_trung.png")

# 11 error change val_full
L=["L1\nnhầm lớp","L2\nhộp lệch","L3\n<16 px","L4\n16–32 px","L5\nche/cắt","L6\nđk khó","L7\nvật rõ","L8\nbáo nhầm"]
e0=np.array([2522,20179,18051,17761,6848,1364,982,37910]); e1=np.array([2444,20181,18599,17976,7012,1384,1023,35562]); e2=np.array([2462,20213,18274,17102,6572,1234,956,38101])
p1=(e1/e0-1)*100; p2=(e2/e0-1)*100
f,ax=plt.subplots(figsize=(10,4.2)); lx=np.arange(8); w=0.36
b1=ax.bar(lx-w/2,p1,w-0.03,color=O,label="M1 vòng 3"); b2=ax.bar(lx+w/2,p2,w-0.03,color=B,label="M2 vòng 3")
for bs,vals in [(b1,p1),(b2,p2)]:
  for b,v in zip(bs,vals): ax.text(b.get_x()+b.get_width()/2,v+(0.25 if v>=0 else -0.25),f"{v:+.1f}",ha="center",va="bottom" if v>=0 else "top",fontsize=8,color=TX)
ax.axhline(0,color="#888888",lw=1); ax.set_xticks(lx,L,fontsize=9); ax.set_ylabel("% thay đổi so với M0 (âm = ít lỗi hơn)")
ax.set_ylim(-11.5,5); title(ax,"Số lỗi từng loại so với M0, trên val đầy đủ 10.000 ảnh")
ax.legend(frameon=False,fontsize=9,loc="lower left"); save(f,"loi_so_voi_m0.png")

# 12 AP group delta val_full
g=["pedestrian","lớp yếu","car","xe lớn","traffic light","traffic sign"]
d1=[0.3,0.6,0.1,0.4,0.4,0.4]; d2=[0.9,0.8,0.3,1.1,0.3,0.6]
f,ax=plt.subplots(figsize=(10,3.9)); gx=np.arange(6)
b1=ax.bar(gx-w/2,d1,w-0.03,color=O,label="M1 vòng 3"); b2=ax.bar(gx+w/2,d2,w-0.03,color=B,label="M2 vòng 3")
for bs,vals in [(b1,d1),(b2,d2)]:
  for b,v in zip(bs,vals): ax.text(b.get_x()+b.get_width()/2,v+0.03,f"{v:+.1f}",ha="center",fontsize=8.5,color=TX)
ax.axhline(0,color="#888888",lw=1); ax.set_xticks(gx,g); ax.set_ylabel("điểm AP50 so với M0")
title(ax,"AP50 theo nhóm lớp: tăng so với M0 (val đầy đủ 10.000 ảnh)"); ax.legend(frameon=False,fontsize=9); save(f,"ap_nhom_so_voi_m0.png")

# 13 precision-recall scatter val_full
f,ax=plt.subplots(figsize=(8,4.6))
P2=[69.1,68.8,68.7,69.2]; R2=[63.5,64.1,64.2,64.0]; P1=[69.1,69.5,69.6,70.0]; R1=[63.5,63.1,63.1,63.0]
ax.plot(R2,P2,"-o",color=B,lw=1.5,ms=7,label="M2"); ax.plot(R1,P1,"-o",color=O,lw=1.5,ms=7,label="M1")
ax.plot([63.5],[69.1],"o",color=G,ms=10,label="M0")
for i,(r,p) in enumerate(zip(R2,P2)):
    if i: ax.annotate(f"r{i}",(r,p),xytext=(6,-3),textcoords="offset points",fontsize=9,color=B)
for i,(r,p) in enumerate(zip(R1,P1)):
    if i: ax.annotate(f"r{i}",(r,p),xytext=(-16,4),textcoords="offset points",fontsize=9,color=O)
ax.set_xlabel("Recall@0,25 (%) → tìm được nhiều vật hơn"); ax.set_ylabel("Precision@0,25 (%) → ít báo nhầm hơn")
title(ax,"Precision và recall qua các vòng (val đầy đủ 10.000 ảnh)"); ax.legend(frameon=False,loc="lower left")
save(f,"precision_recall.png")

# 14 simple idea diagram (for short report)
f,ax=canvas(13,3.4)
items=[("1. Tìm chỗ yếu","Chấm thử model, phân lỗi\nthành 8 loại, chọn\n2 chỗ yếu đáng sửa nhất",LGY,"#888888"),
       ("2. Chọn đúng ảnh","Từ kho ảnh chưa gán nhãn,\nchọn 1.000 ảnh có nhiều\nkhả năng chứa chỗ yếu",LO,O),
       ("3. Gán nhãn & học","Chỉ gán nhãn ảnh đã chọn.\nHọc bài mới và ôn lại\nbài cũ (40% mới, 60% cũ)",LB,B),
       ("4. Kiểm tra","Đo lại model,\nlặp lại vòng mới\n(3 vòng)",LGR,GR)]
w=2.75; g=0.45
for i,(h,t,fc,ec) in enumerate(items):
    xx=0.2+i*(w+g); box(ax,xx,0.4,w,2.5,"",fc,ec)
    ax.text(xx+w/2,2.45,h,ha="center",fontsize=12,fontweight="bold",color=TX); ax.text(xx+w/2,1.35,t,ha="center",va="center",fontsize=10,color=TX,linespacing=1.5)
    if i<3: arr(ax,xx+w+0.03,1.65,xx+w+g-0.03,1.65)
ax.annotate("",xy=(1.55,0.36),xytext=(11.4,0.36),arrowprops=dict(arrowstyle="-|>",color=B,lw=1.6,connectionstyle="arc3,rad=-0.12"))
ax.text(6.5,-0.85,"lặp lại 3 vòng",color=B,ha="center",fontsize=10)
ax.set_ylim(-1.1,3.4); save(f,"y_tuong_don_gian.png")
print("ok")

# ---- simple-report charts
f,axs=plt.subplots(1,2,figsize=(11,3.9),sharey=True)
for ax,vals,base,t in [(axs[0],[-0.7,1.1],50.0,"Tập val 1.000 ảnh (M0: 50,0)"),(axs[1],[0.4,0.7],48.8,"Toàn bộ val 10.000 ảnh (M0: 48,8)")]:
    bs=ax.bar(range(2),vals,0.5,color=[O,B])
    for bb,v in zip(bs,vals): ax.text(bb.get_x()+bb.get_width()/2,v+(0.05 if v>=0 else -0.05),f"{v:+.1f} điểm".replace(".",","),ha="center",va="bottom" if v>=0 else "top",fontsize=11,color=TX,fontweight="bold")
    ax.axhline(0,color="#888888",lw=1.2); ax.set_xticks(range(2),["Fine-tune truyền thống\n(chỉ dữ liệu mới)","Phương pháp đề xuất\n(dữ liệu mới + replay)"])
    ax.set_xlim(-0.6,1.6); ax.set_ylim(-1.2,1.5); title(ax,t)
axs[0].set_ylabel("mAP50: chênh lệch so với M0")
f.tight_layout(); save(f,"don_gian_ket_qua.png")

f,ax=plt.subplots(figsize=(10,3.9))
xs=np.arange(4)
ax.plot(xs,[50.0,50.4,50.2,51.1],"-o",color=B,lw=2.2,ms=8,label="Phương pháp đề xuất (dữ liệu mới + replay 60% cũ)")
ax.plot(xs,[50.0,50.1,48.6,49.3],"-o",color=O,lw=2.2,ms=8,label="Fine-tune truyền thống (chỉ dữ liệu mới)")
ax.axhline(50.0,color=G,lw=1,ls="--"); ax.text(3.05,49.95,"mức M0",color=T2,fontsize=9,va="top",ha="center")
ax.annotate("quên lớp hiếm\n(xe máy −9,9 AP)",(2,48.6),xytext=(1.05,48.62),color=O,fontsize=10,arrowprops=dict(arrowstyle="-",color=O))
for xx,a in zip(xs[1:],[50.4,50.2,51.1]): ax.annotate(f"{a:.1f}",(xx,a),xytext=(0,8),textcoords="offset points",ha="center",fontsize=9,color=B)
for xx,a in zip(xs[1:],[50.1,48.6,49.3]): ax.annotate(f"{a:.1f}",(xx,a),xytext=(0,-16),textcoords="offset points",ha="center",fontsize=9,color=O)
ax.set_xticks(xs,["M0","Vòng 1","Vòng 2","Vòng 3"]); ax.set_ylabel("mAP50 (%)")
title(ax,"mAP50 qua từng vòng trên val 1.000 ảnh"); ax.legend(frameon=False,fontsize=9,loc="upper left"); save(f,"don_gian_qua_vong.png")

f,ax=plt.subplots(figsize=(10,3.6))
lab=["Vòng 1\ntruck/bus\nnhầm lớp","Vòng 1\ncar\nhộp lệch","Vòng 2\ncar\nhộp lệch","Vòng 2\ntruck/bus\nnhầm lớp","Vòng 3\npedestrian\nvật nhỏ","Vòng 3\ntruck/bus\nbị che"]
v=[2.3,2.7,2.2,2.0,3.0,2.7]
bs=ax.bar(range(6),v,0.55,color=B)
for b,val in zip(bs,v): ax.text(b.get_x()+b.get_width()/2,val+0.05,f"×{val:.1f}".replace(".",","),ha="center",fontsize=10,color=TX)
ax.axhline(1,color=G,lw=1.2); ax.text(5.4,1.05,"chọn ngẫu nhiên",fontsize=9,color=T2,ha="right")
ax.set_xticks(range(6),lab,fontsize=9); ax.set_ylim(0,3.5); ax.set_ylabel("hệ số trúng")
title(ax,"Hệ số trúng: ảnh được chọn chứa lỗi mục tiêu nhiều gấp bao nhiêu lần trung bình")
save(f,"don_gian_chon_trung.png")

# ---- traditional vs proposed diagram
f,ax=canvas(13,5.4)
ax.text(0.2,5.05,"Fine-tune truyền thống và phương pháp đề xuất",fontsize=13,fontweight="bold",color=TX)
ax.text(0.2,4.45,"Truyền thống",fontsize=11,fontweight="bold",color=O)
box(ax,0.2,3.0,2.6,1.2,"Model hiện tại",LGY,"#888888",fs=10)
box(ax,3.4,3.0,3.3,1.2,"Gán nhãn một lô ảnh mới\n(ngẫu nhiên hoặc ca khó)",LO,O,fs=10)
box(ax,7.3,3.0,2.6,1.2,"Fine-tune\nchỉ trên ảnh mới",LO,O,fs=10)
box(ax,10.5,3.0,2.3,1.2,"Học cái mới,\nquên cái cũ",LO,O,fs=10)
arr(ax,2.85,3.6,3.35,3.6); arr(ax,6.75,3.6,7.25,3.6); arr(ax,9.95,3.6,10.45,3.6)
ax.text(0.2,2.45,"Đề xuất",fontsize=11,fontweight="bold",color=B)
box(ax,0.2,0.6,2.6,1.6,"Phân tích lỗi\n8 loại × 6 nhóm lớp\n→ chốt 2 điểm yếu",LB,B,fs=10)
box(ax,3.4,0.6,3.3,1.6,"Chọn 1.000 ảnh từ kho\nchưa gán nhãn, không\ncần nhãn (active learning)",LB,B,fs=10)
box(ax,7.3,0.6,2.6,1.6,"Fine-tune trên\n40% ảnh mới\n+ 60% ảnh cũ (replay)",LB,B,fs=10)
box(ax,10.5,0.6,2.3,1.6,"Sửa điểm yếu,\ngiữ kiến thức cũ\n→ lặp 3 vòng",LGR,GR,fs=10)
arr(ax,2.85,1.4,3.35,1.4); arr(ax,6.75,1.4,7.25,1.4); arr(ax,9.95,1.4,10.45,1.4)
save(f,"so_sanh_hai_cach.png")
