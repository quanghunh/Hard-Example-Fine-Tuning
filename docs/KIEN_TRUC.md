# Kiến trúc hệ thống · M35 Hard Example Fine-Tuning

**Nhóm:** Vạn sự tùy duyên  · **Cập nhật:** 13/12/2026 · **Phạm vi:** pipeline đợt cuối trong [`src/`](../src/)

Tài liệu này mô tả hệ thống được tổ chức thế nào: gồm những lớp nào, module nào gọi module nào, dữ liệu chảy qua một vòng lặp ra sao, và file nào nằm ở đâu. Cách từng thuật toán hoạt động nằm ở [Đặc tả và thiết kế](DAC_TA_THIET_KE.md). Cách kiểm thử nằm ở [Tài liệu kiểm thử](KIEM_THU.md).

Các sơ đồ viết bằng Mermaid, GitHub hiển thị trực tiếp khi mở file.

---

## 1. Sơ đồ tổng thể

Hệ thống có 4 lớp. Dữ liệu đi một chiều từ trên xuống: lớp dưới chỉ đọc kết quả của lớp trên, không sửa ngược.

```mermaid
flowchart TB
    subgraph L1["1 · Lớp dữ liệu"]
        direction LR
        BDD[("BDD100K gốc<br/>ảnh 100K + nhãn JSON 1,45 GB")]
        PROF["profile.csv<br/>thẻ từng ảnh: thời điểm, thời tiết,<br/>cảnh, số vật từng lớp"]
        DS[("data/prepared<br/>ảnh đã chép, nhãn YOLO,<br/>nhãn pool ẩn, file danh sách")]
        BDD -->|"survey.py<br/>đọc theo từng phần"| PROF
        PROF -->|"split.py<br/>27 tầng"| DS
        BDD -->|"prepare.py<br/>chép ảnh, đổi nhãn"| DS
    end

    subgraph L2["2 · Lớp xử lý (không cần GPU)"]
        direction LR
        ERR["errors.py<br/>phân 8 loại lỗi L1–L8<br/>xếp ưu tiên điểm yếu"]
        SEL["loop.py · select<br/>chọn ảnh không nhìn nhãn<br/>60% điểm yếu · 30% bất định · 10% ngẫu nhiên"]
        HIT["loop.py · hit_rate<br/>mở nhãn, đo hệ số trúng"]
        ERR --> SEL --> HIT
    end

    subgraph L3["3 · Lớp model (cần GPU)"]
        direction LR
        M0["M0<br/>YOLO11n, 7.000 ảnh, 60 epoch"]
        FT["Fine-tune mỗi vòng<br/>M2: 1.000 mới + 1.500 cũ<br/>M1: 1.000 mới"]
        PRED["Dự đoán<br/>test, pool (gốc + lật), val"]
        M0 --> PRED
        FT --> PRED
    end

    subgraph L4["4 · Lớp đánh giá và báo cáo"]
        direction LR
        EV["evaluate.py<br/>mAP50, recall, precision<br/>bootstrap 1.000 lần"]
        RP["report.py<br/>KET_QUA.md, ngưỡng thành công"]
        PK["pack.py<br/>gói dữ liệu, gói kết quả"]
        EV --> RP --> PK
    end

    DS --> M0
    PRED --> ERR
    HIT --> FT
    PRED --> EV
    RP --> DOC["docs/bao-cao/, web/<br/>báo cáo, biểu đồ, web demo"]
```

### 1.1 Môi trường chạy

Hệ thống chạy ở hai nơi. Code giống hệt nhau, chỉ khác biến `SCALE` và thư mục gốc `M35_ROOT`.

```mermaid
flowchart LR
    subgraph PC["PC của nhóm · RTX 5050 8 GB"]
        direction TB
        DK["Docker<br/>pytorch 2.9.1 · CUDA 12.8<br/>ultralytics 8.4.235 · JupyterLab"]
        S1["Khảo sát kho, chia tập,<br/>chuẩn bị dữ liệu"]
        X1["Chạy thử quy mô nhỏ<br/>train 700 · test 300 · val 100 · pool 1.000<br/>chay_thu.ipynb"]
        DK --- S1
        DK --- X1
    end
    subgraph GPU["GPU thuê theo giờ · RTX 4090 24 GB"]
        direction TB
        NB["chay_chinh_thuc.ipynb<br/>gọi cli.py chạy nền"]
        X10["Chạy chính thức<br/>train 7.000 · test 3.000 · val 1.000 (+10.000) · pool 10.000<br/>khoảng 2 giờ 47 phút"]
        NB --- X10
    end
    PC -->|"pack.data()<br/>m35_runpod.zip<br/>(code + ảnh + nhãn, nhãn pool vẫn ẩn)"| GPU
    GPU -->|"pack.results()<br/>m35_ketqua_chinh-thuc.zip<br/>(bảng kết quả + best.pt)"| PC
```

| | PC (chạy thử quy mô nhỏ) | GPU thuê (chạy chính thức) |
|---|---|---|
| Phần cứng | RTX 5050 8 GB | RTX 4090 24 GB |
| Cách dựng | `docker/docker-compose.yml`, gắn thư mục repo vào `/workspace` | Template PyTorch có sẵn, notebook tự cài `ultralytics==8.4.235` nếu thiếu |
| `SCALE` | 1 | 10 |
| Notebook | `chay_thu.ipynb` | `chay_chinh_thuc.ipynb` |
| Kết quả | `results/chay-thu/` | `results/chinh-thuc/` |
| Việc riêng | Khảo sát kho, chia tập, chép ảnh, đóng gói | Train và chấm |

---

## 2. Sơ đồ module

Mỗi ô là một file trong `src/`. Mũi tên `A --> B` nghĩa là **A import B**, lấy đúng theo câu lệnh `import` trong code. Mũi tên nét đứt là import bên trong hàm (chỉ nạp khi cần).

```mermaid
flowchart TD
    V2["cli.py<br/>CLI: m0 · phan-tich · chay · tat-ca · cuoi"]
    RP["report.py<br/>final()"]
    LP["loop.py<br/>train_m0 · select · hit_rate · phan_tich · de_xuat · run_round"]
    ER["errors.py<br/>classify · rank · rank_v2 · analyze"]
    EV["evaluate.py<br/>predict · match · ap101 · Scorer · report"]
    SP["split.py<br/>stratified · main"]
    PR["prepare.py<br/>yolo_lines · main"]
    PK["pack.py<br/>data · results"]
    BS["bdd_stream.py<br/>iter_frames · boxes_of"]
    CM["common.py<br/>ROOT · CFG · Ctx · iou_mat · profile · nhóm tầng"]
    CFG[("config.yaml")]
    UL[["ultralytics YOLO<br/>(thư viện ngoài)"]]

    V2 --> CM
    V2 --> LP
    V2 --> RP
    V2 -.-> PK
    RP --> CM
    RP --> EV
    RP --> ER
    RP --> LP
    LP --> CM
    LP --> EV
    LP --> ER
    LP -.->|stratified_old| SP
    ER --> CM
    ER --> EV
    EV --> CM
    SP --> CM
    PR --> CM
    PR --> BS
    PK --> CM
    CM --> CFG
    LP -.->|"train, predict, embed"| UL
    EV -.->|predict| UL
```

| Module | Vai trò | Import nội bộ |
|---|---|---|
| `common.py` | Đường dẫn (`ROOT`, `DS`), cấu hình (`CFG`), danh sách lớp, lớp `Ctx` gom mọi đường dẫn theo `SCALE`, hàm IoU, đọc `profile.csv`, nhóm tầng | không |
| `bdd_stream.py` | Đọc file nhãn JSON 1,45 GB theo từng phần, đổi tên lớp, cắt hộp về khung ảnh | không |
| `split.py` | Chia train / test / val / pool theo 27 tầng, ghi `SPLIT.md` | `common` |
| `prepare.py` | Chép ảnh, ghi nhãn YOLO, giấu nhãn pool, ghi nhãn đầy đủ `gt_*.pkl.gz`, file danh sách | `common`, `bdd_stream` |
| `evaluate.py` | Dự đoán một tập, ghép dự đoán với nhãn, AP 101 điểm, chấm theo lát cắt, bootstrap | `common` |
| `errors.py` | Phân 8 loại lỗi, xếp ưu tiên điểm yếu (bản đầu và bản đang dùng) | `common`, `evaluate` |
| `loop.py` | Train M0, dự đoán pool, điểm chọn ảnh, k-center, chọn ảnh, mở nhãn, hệ số trúng, phiếu phân tích, đề xuất chốt, fine-tune | `common`, `evaluate`, `errors`, `split` (trong hàm) |
| `report.py` | Chấm cuối trên val và val đầy đủ, đối chiếu ngưỡng thành công | `common`, `evaluate`, `errors`, `loop` |
| `pack.py` | Đóng gói dữ liệu mang lên GPU thuê, đóng gói kết quả mang về | `common` |
| `cli.py` | Giao diện dòng lệnh, điều phối cả đợt | `common`, `loop`, `report`, `pack` (trong hàm) |

Ngoài `src/`:

- `tools/viz_data.py`, `viz_web.py`: vẽ ảnh minh họa cho báo cáo và trang web demo từ file dự đoán đã lưu. Không import module pipeline.
- `tools/build_pdf.py`, `ve_bieu_do.py`, `ve_ket_qua.py`: dựng PDF và vẽ biểu đồ báo cáo.
- `src/survey.py`: khảo sát kho, tạo `profile.csv`.
- Notebook `chay_chinh_thuc.ipynb` không gọi hàm trực tiếp. Nó chạy `python src/cli.py <lệnh>` dưới nền và đọc lại file kết quả, nên đóng trình duyệt không làm dừng tiến trình.

**Nguyên tắc phụ thuộc:**

- Chỉ `loop.py` và `evaluate.py` cần `ultralytics`, và chỉ import nó **bên trong hàm** train hoặc dự đoán. Phần phân loại lỗi, xếp ưu tiên, chọn ảnh, chấm điểm chạy được trên máy không có GPU. Bộ kiểm thử dựa vào điều này.
- `common.py` không import module nào khác của dự án, nên không có vòng phụ thuộc.

---

## 3. Luồng dữ liệu của một vòng lặp

Một vòng r (r = 1, 2, 3) của nhánh M2. Nhánh M1 đi cùng luồng, chỉ khác ba chỗ: bước 1–2 dùng `errors.analyze()` và tự lấy 2 điểm yếu ưu tiên cao nhất thay vì theo quy tắc chốt; bước 3 chấm điểm ảnh bằng tổng độ tin cậy của nhóm lớp (`weakness_score`) thay vì điểm riêng theo loại lỗi (`weakness_score_v2`); bước 5 không trộn ảnh cũ.

```mermaid
sequenceDiagram
    autonumber
    participant V as cli.py
    participant L as loop.py
    participant E as evaluate.py
    participant R as errors.py
    participant D as data/prepared
    participant Y as YOLO (GPU)

    Note over V,Y: Bước 1 · Phân tích lỗi model vòng trước
    V->>L: phan_tich(ctx, r)
    L->>E: predict(model r−1, "test")
    E->>Y: dự đoán 3.000 ảnh test
    L->>L: predict_pool(model r−1, pool còn lại)
    L->>Y: dự đoán pool, ảnh gốc + ảnh lật
    L->>R: classify(dự đoán test, nhãn test)
    R-->>L: danh sách lỗi L1–L8 theo nhóm lớp
    L->>R: rank_v2(lỗi, lịch sử các vòng, hệ số trúng vòng trước)
    R-->>L: bảng xếp hạng điểm yếu, 3 ứng viên

    Note over V,Y: Bước 2 · Chốt 2 điểm yếu
    L->>L: de_xuat(): áp quy tắc chốt
    L-->>V: PHAN_TICH_VONG_r.md, LY_DO_CHOT_VONG_r.md

    Note over V,Y: Bước 3 · Chọn 1.000 ảnh, KHÔNG đọc nhãn pool
    V->>L: run_round(ctx, "m2", r, 2 điểm yếu)
    L->>L: select(): điểm ảnh từ dự đoán, lấy dư 4 lần ứng viên
    L->>Y: embed() đặc trưng ảnh ứng viên
    L->>L: k_center(): lọc đa dạng, mỗi tầng ≤ 40%

    Note over V,Y: Bước 4 · Mở nhãn và đo hệ số trúng
    L->>D: reveal(): chép nhãn 1.000 ảnh từ pool_labels_hidden sang labels
    L->>R: classify(dự đoán pool đã chọn, nhãn vừa mở)
    L->>L: hit_rate(): lỗi đúng điểm yếu mỗi ảnh ÷ cùng số đó trên test
    L-->>V: selected.txt, selection.json, NHAT_KY.md

    Note over V,Y: Bước 5 · Fine-tune
    L->>L: stratified_old(): bốc 1.500 ảnh cũ theo tầng (chỉ M2)
    L->>Y: train_round(): 12 epoch từ model r−1, lr0 1e-4, khóa 10 lớp đầu

    Note over V,Y: Bước 6 · Chọn checkpoint và ghi lỗi
    Y-->>L: best.pt (checkpoint tốt nhất theo test)
    L->>E: predict(model r, "test")
    L->>R: classify() → loi_m2_r.json cho vòng sau
```

Điểm cần chú ý trong luồng:

- **Val không xuất hiện ở bất kỳ bước nào.** Mọi quyết định trong vòng (chốt điểm yếu, chọn checkpoint) dùng test. Val chỉ được đọc ở `report.final()` sau vòng 3.
- **Nhãn pool chỉ được đọc ở bước 4**, và chỉ của 1.000 ảnh vừa chọn. Bước 3 dùng dự đoán của model và thẻ cấp ảnh (thời điểm, thời tiết) có sẵn cho mọi ảnh.

---

## 4. Thư mục dữ liệu và kết quả

Thư mục gốc `ROOT` mặc định là thư mục gốc của repo. Đổi bằng biến môi trường `M35_ROOT` (Docker đặt `/workspace`).

| Đường dẫn (tính từ `ROOT`) | Nội dung | Tạo bởi | Có trong git? |
|---|---|---|---|
| `data/bdd100k/images_hf/images/100k/{train,val}/` | Ảnh gốc BDD100K | Tải tay | Không |
| `data/bdd100k/labels/bdd100k_labels_images_{train,val}.json` | Nhãn gốc | Tải tay | Không |
| `data/profile.csv` | Thẻ của 79.863 ảnh có nhãn | `src/survey.py` | Không |
| `data/prepared/splits/x{1,10}/{train,test,val,pool}.txt`, `splits/val_full.txt` | Kết quả chia tập | `split.py` | Không |
| `data/prepared/meta/profile.csv` | Thẻ của các ảnh trong 4 tập + toàn bộ val | `split.py` | Không |
| `data/prepared/images/<split>/<thư mục con>/*.jpg` | Ảnh đã chép (30.000 ảnh) | `prepare.py` | Không |
| `data/prepared/labels/...` | Nhãn YOLO của train, test, val, val đầy đủ, và ảnh pool **đã mở** | `prepare.py`, `loop.reveal` | Không |
| `data/prepared/pool_labels_hidden/` | Nhãn YOLO và `gt_pool.pkl.gz` của pool, **ẩn** | `prepare.py` | Không |
| `data/prepared/meta/gt_{train,test,val,val_full}.pkl.gz` | Nhãn đầy đủ kèm cờ bị che, cắt mép (dùng để phân loại lỗi) | `prepare.py` | Không |
| `data/prepared/x{1,10}_{tập}.txt`, `val_full.txt` | File danh sách ảnh, đường dẫn tương đối `./images/...` | `prepare.py` | Không |
| `data/prepared/chinh-thuc_m2_r1_ft.txt`, ... | Danh sách ảnh fine-tune từng vòng | `loop.run_round` | Không |
| `runs/{bản chạy}/m0/` | M0: `weights/best.pt`, `results.csv`, `DONE` | `loop.train_m0` | Không |
| `runs/{bản chạy}/{m1,m2}_r{1,2,3}/` | 6 model vòng lặp | `loop.train_round` | Không |
| `results/SPLIT.md` | Bảng chia tập 27 tầng | `split.py` | **Có** |
| `results/{bản chạy}/KET_QUA.md`, `cham_val_*.md` | Chấm cuối | `report.final` | **Có** |
| `results/{bản chạy}/PHAN_TICH_VONG_*.md/json`, `LY_DO_CHOT_VONG_*.md` | Phiếu phân tích, lý do chốt | `loop.phan_tich`, `loop.de_xuat` | **Có** |
| `results/{bản chạy}/loi_*.md/json` | 8 loại lỗi của từng model trên test | `errors.analyze`, `loop.run_round` | **Có** |
| `results/{bản chạy}/vong/{m1,m2}/r*/selected.txt, selection.json` | Ảnh đã chọn, thành phần, hệ số trúng | `loop.run_round` | **Có** |
| `results/{bản chạy}/NHAT_KY.md`, `bieu_do/` | Nhật ký chạy, biểu đồ | `Ctx.log`, `tools/ve_ket_qua.py` | **Có** |
| `results/{bản chạy}/eval/pred_*.pkl.gz` | Dự đoán đã lưu | `evaluate.predict` | Không |
| `results/{bản chạy}/_cache/pool_pred_*.pkl.gz` | Dự đoán pool đã lưu | `loop.predict_pool` | Không |
| `data/m35_runpod.zip`, `results/m35_ketqua_*.zip` | Gói mang đi, gói mang về | `pack.py` | Không |

`{bản chạy}` là `chay-thu` (`SCALE` = 1) hoặc `chinh-thuc` (`SCALE` = 10). Danh sách ảnh `x1_*` thuộc bản chạy thử, `x10_*` thuộc bản chính thức.

**Cái gì nằm ngoài git và vì sao.** File [`.gitignore`](../.gitignore) loại dữ liệu (`data/`), nhãn ẩn (`pool_labels_hidden/`), model (`runs/`, `*.pt`), file dự đoán (`*.pkl.gz`, `eval/`, `_cache/`) và gói nén (`*.zip`). Lý do:

- BDD100K có giấy phép riêng, nhóm không phân phối lại.
- Model và dự đoán nặng hàng trăm MB, và tạo lại được từ code + dữ liệu.
- Nhãn pool phải luôn ẩn để mô phỏng đúng việc "chưa gán nhãn".

Những gì giữ trong git đủ để đọc lại toàn bộ kết quả và kiểm tra (xem [Tài liệu kiểm thử](KIEM_THU.md), các test TC-31 đến TC-35 đọc trực tiếp những file này).

---

## 5. Liên kết

- [Đặc tả và thiết kế](DAC_TA_THIET_KE.md): yêu cầu, công thức, tham số.
- [Tài liệu kiểm thử](KIEM_THU.md).
- [README](../README.md): cài đặt và lệnh chạy.
- [Báo cáo chi tiết đợt cuối](bao-cao/BAO_CAO_DOT_CUOI.md).
- [Sổ quyết định](SO_QUYET_DINH.md).
