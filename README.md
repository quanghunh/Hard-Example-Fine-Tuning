# M35 · Hard Example Fine-Tuning trên BDD100K

**Build Phase · L2 · T045 · M35** · Nhóm **Vạn sự tùy duyên**

Dự án cải thiện model nhận diện vật thể giao thông (YOLO11n) bằng cách tìm đúng chỗ model đang yếu, chọn ảnh khó cho chỗ yếu đó để gán nhãn, rồi fine-tune lại mà không làm model quên kiến thức cũ.

[Báo cáo tóm tắt](docs/bao-cao/BAO_CAO_TOM_TAT.md) ([PDF](docs/bao-cao/BAO_CAO_TOM_TAT.pdf)) · [Báo cáo chi tiết](docs/bao-cao/BAO_CAO_DOT_CUOI.md) ([PDF](docs/bao-cao/BAO_CAO_DOT_CUOI.pdf)) · [Web demo](https://c5-app-045.netlify.app/)

![Cùng một ảnh, trước và sau khi fine-tune](docs/bao-cao/img/du_lieu/m0_vs_m2.jpg)

*Hai ảnh ví dụ được chọn để minh họa, so model gốc M0 với M2 sau 3 vòng. Xanh: tìm đúng. Đỏ nét đứt: bị sót. Vàng: báo nhầm.*

## Bài toán

Ảnh từ camera hành trình thì nhiều, nhưng ảnh có nhãn thì đắt. Dự án trả lời hai câu hỏi:

1. **Nên gán nhãn ảnh nào** để model tiến bộ nhiều nhất?
2. **Nên fine-tune thế nào** để sửa điểm yếu mà không mất những gì đã học?

## Hard example là gì

Hard example là dữ liệu mà model hiện tại nhận diện sai hoặc không chắc chắn. Dự án định nghĩa ở hai cấp:

- **Cấp vật:** một vật bị sót, gọi nhầm lớp, khoanh lệch, hoặc một hộp báo nhầm. Mỗi lỗi thuộc 1 trong 8 loại L1–L8.
- **Cấp ảnh:** một ảnh chưa có nhãn, được dự đoán là chứa nhiều lỗi thuộc điểm yếu đang cần sửa.

## Cách làm

```mermaid
flowchart LR
    A[Chia tập theo 27 tầng<br/>train 7.000 · test 3.000<br/>val 1.000 · pool 10.000] --> B[Train M0<br/>phân 8 loại lỗi]
    B --> C[Chốt 2 điểm yếu<br/>loại lỗi × nhóm lớp]
    C --> D[Chọn 1.000 ảnh từ pool<br/>không cần nhãn]
    D --> E[Mở nhãn<br/>đo hệ số trúng]
    E --> F[Fine-tune]
    F -->|lặp 3 vòng| C
    F --> G[Chấm cuối trên val niêm phong]
```

Dự án so sánh hai cách fine-tune:

| Nhánh | Dữ liệu fine-tune mỗi vòng | Cách chốt điểm yếu |
|---|---|---|
| **M1** (truyền thống) | 1.000 ảnh khó mới | Tự lấy 2 điểm yếu ưu tiên cao nhất |
| **M2** (đề xuất) | 1.000 ảnh khó mới + 1.500 ảnh cũ | Theo phiếu phân tích và bộ quy tắc nhóm chốt |

> Trong dự án này, **test** là tập ra quyết định (chọn checkpoint, phân tích lỗi), còn **val** là tập niêm phong chỉ dùng để chấm cuối.

## Kết quả

mAP50 (IoU 0,5, 9 lớp):

| Model | Val 1.000 ảnh | Toàn bộ val 10.000 ảnh |
|---|---:|---:|
| M0, model gốc | 50,0 | 48,8 |
| M1 vòng 3 | 49,3 | 49,2 |
| **M2 vòng 3** | **51,1** (+1,1\*) | **49,5** (+0,7\*) |

\* Chênh lệch so với M0 có ý nghĩa thống kê (bootstrap 1.000 lần, khoảng tin cậy 95%). Trên val 1.000 ảnh, khoảng này là [+0,0; +2,3], tức là sát biên.

- **Ôn ảnh cũ giúp model ổn định.** M2 không vòng nào thấp hơn M0. M1 tụt dưới M0 ở vòng 2, trong đó xe máy mất 9,9 điểm AP.
- **Chọn ảnh trúng điểm yếu.** Ảnh M2 chọn chứa lỗi mục tiêu nhiều gấp 2,0 đến 3,0 lần trung bình, dù lúc chọn chưa có nhãn.
- **Đạt 3/4 ngưỡng thành công** chốt trước khi chạy. Ngưỡng chưa đạt: recall nhóm xe tải và xe buýt chỉ tăng 1,0 điểm, mục tiêu là 3 điểm.
- **Hạn chế:** mới chạy với một seed, và việc gán nhãn là mô phỏng bằng nhãn có sẵn.

Bảng đầy đủ ở [`results/chinh-thuc/KET_QUA.md`](results/chinh-thuc/KET_QUA.md).

## Cấu trúc repo

```
├── configs/config.yaml     mọi tham số, ghi kèm lý do
├── src/                    pipeline
│   ├── cli.py              lệnh chạy: m0, phan-tich, chay, tat-ca, cuoi, dong-goi
│   ├── survey.py           khảo sát kho ảnh
│   ├── split.py            chia tập theo 27 tầng
│   ├── prepare.py          chép ảnh, đổi nhãn sang YOLO, giấu nhãn pool
│   ├── errors.py           phân 8 loại lỗi, xếp ưu tiên điểm yếu
│   ├── loop.py             train M0, chọn ảnh, fine-tune từng vòng
│   ├── evaluate.py         mAP, recall, precision, bootstrap
│   ├── report.py           bảng chấm cuối
│   ├── pack.py             đóng gói dữ liệu và kết quả
│   ├── common.py           đường dẫn và hàm dùng chung
│   └── bdd_stream.py       đọc file nhãn lớn theo từng phần
├── notebooks/              chạy chính thức, chạy thử
├── docker/                 môi trường có GPU
├── tests/                  bộ kiểm thử tự động
├── tools/                  vẽ biểu đồ, dựng PDF báo cáo
├── results/                kết quả thật: chinh-thuc/, chay-thu/, SPLIT.md
├── docs/                   tài liệu và báo cáo
├── web/                    trang demo, chạy model ngay trong trình duyệt
└── archive/                các đợt trước, để tra cứu
```

`data/`, `runs/` và file `*.pt` không nằm trong git, được tạo ra khi chạy.

## Bắt đầu nhanh

**Chạy bộ kiểm thử** (không cần GPU, không cần dữ liệu):

```bash
pip install -r requirements-dev.txt
pytest
```

**Mở web demo trên máy:**

```bash
python -m http.server 8000 --directory web
```

Vào http://localhost:8000. Trang `upload.html` cho tải ảnh lên để so sánh M0 và M2. Cần có mạng để tải thư viện ONNX Runtime.

**Chạy lại toàn bộ pipeline** (cần GPU và BDD100K):

```bash
pip install -r requirements.txt
python src/survey.py --labels data/bdd100k/labels --images data/bdd100k/images_hf/images/100k --out data
python src/split.py --profile data/profile.csv
python src/prepare.py
python src/cli.py tat-ca --scale 10 --workers 8
```

Lần chạy chính thức mất khoảng 2 giờ 47 phút trên một RTX 4090. Chi tiết: [chạy trên PC](docs/HUONG_DAN_CHAY.md) · [chạy trên GPU thuê](docs/HUONG_DAN_RUNPOD.md).

## Tài liệu

| Tài liệu | Nội dung |
|---|---|
| [Kế hoạch](docs/KE_HOACH.md) | Câu hỏi, quy trình, ngưỡng thành công chốt trước khi chạy |
| [Kiến trúc](docs/KIEN_TRUC.md) | Sơ đồ hệ thống, module, luồng dữ liệu một vòng lặp |
| [Đặc tả và thiết kế](docs/DAC_TA_THIET_KE.md) | Yêu cầu, định dạng dữ liệu, thuật toán, tham số |
| [Kiểm thử](docs/KIEM_THU.md) | Chiến lược và danh sách test case |
| [Sổ quyết định](docs/SO_QUYET_DINH.md) · [Vấn đề đã gặp](docs/VAN_DE.md) | Nhóm đã chốt gì, vì sao, và gặp khó ở đâu |
| [Các đợt trước](archive/README.md) | Báo cáo và kết quả trước đợt cuối |

## Dữ liệu và trích dẫn

Dữ liệu: Yu et al., *BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning*, CVPR 2020. Dữ liệu được dùng cho nghiên cứu và giáo dục theo giấy phép của UC Berkeley, và không được phân phối lại trong repo ngoài một số ảnh minh họa. Model: Ultralytics YOLO11n.
