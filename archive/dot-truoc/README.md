# M35 · Hard Example Fine-Tuning với Active Learning trên BDD100K

**Build Phase · L2 · T045 · M35**

Dự án trả lời câu hỏi: *nếu mỗi vòng ta biết model phát hiện vật thể đang yếu ở đâu, rồi chọn đúng ảnh để gán nhãn cho điểm yếu đó, model có tốt lên nhanh hơn so với chọn ảnh ngẫu nhiên không, và tiết kiệm được bao nhiêu công gán nhãn?*

Model: YOLO11n (Ultralytics), ảnh 960 px. Dữ liệu: BDD100K (10 lớp detection).

Báo cáo đầy đủ: [docs/BAO_CAO.md](docs/BAO_CAO.md) · Kế hoạch ban đầu: [docs/KE_HOACH.md](docs/KE_HOACH.md)

![Pipeline](docs/img/so_do_pipeline.png)

## Kết quả chính

Ba cách chọn ảnh được so sánh với cùng số ảnh (3 vòng × 500 ảnh) và cùng cách train:

| Nhánh | Cách chọn 500 ảnh mỗi vòng |
|---|---|
| Random | Ngẫu nhiên (đối chứng) |
| **Targeted** | 300 ảnh nhắm điểm yếu + 150 ảnh model không chắc chắn + 50 ảnh ngẫu nhiên, **không dùng nhãn** |
| Oracle | Như Targeted nhưng được nhìn nhãn thật (mức trần) |

Kết quả trên **holdout** 5.000 ảnh, niêm phong và chỉ chấm một lần:

| Chỉ số (%) | M0 | Random | **Targeted** | Oracle |
|---|---:|---:|---:|---:|
| mAP50 (9 lớp) | 45,6 | 46,6 | **48,9** | 47,6 |
| mAP50 lớp yếu (rider, xe máy, xe đạp) | 28,7 | 29,7 | **33,7** | 31,1 |
| Recall@0,25 vật lớp yếu | 31,0 | 26,1 | **31,4** | 30,0 |

- Targeted hơn Random **+2,3 mAP50** [+1,7; +3,1] và **+5,4 điểm recall lớp yếu** [+3,5; +7,7] (khoảng tin cậy 95%, bootstrap ghép cặp). Cả 4 ngưỡng thành công chốt trước khi train đều đạt.
- Chỉ sau **1 vòng** (thêm 500 ảnh), Targeted đã vượt Random sau **3 vòng** (thêm 1.500 ảnh).
- Thử thêm (Bước 9, trên test): **cắt ảnh thành 4 ô khi dự đoán** nâng mAP50 từ 47,0% lên 51,2% và recall vật < 16 px từ 31% lên 52%, đổi lại dự đoán chậm khoảng 5 lần. **Giả lập ảnh đêm khi train** không có tác dụng.

## Cấu trúc thư mục

```
├── README.md
├── requirements.txt
├── configs/
│   └── config.yaml            # mọi tham số, chốt trước khi train (Bước 0)
├── scripts/                   # code từng bước
│   ├── bdd_stream.py          # đọc file nhãn BDD100K lớn theo từng phần
│   ├── step1_profile.py       # Bước 1: khảo sát dữ liệu
│   ├── step2_split.py         # Bước 2–3: chia 5 tập theo tầng, lát cắt test
│   ├── step4_yolo.py          # Bước 4: nhãn YOLO, danh sách ảnh, giấu nhãn pool
│   ├── relocate_paths.py      # cập nhật đường dẫn khi đổi thư mục / máy
│   ├── step5_train_m0.py      # Bước 5: train M0
│   ├── eval_slices.py         # Bước 6, 8: dự đoán và chấm theo lát cắt
│   ├── al_round.py            # Bước 7: một vòng active learning (3 nhánh)
│   ├── compare_rounds.py      # so sánh model, khoảng tin cậy ghép cặp
│   ├── step9a_night_aug.py    # Bước 9a: giả lập ảnh đêm khi train
│   └── step9b_tiles.py        # Bước 9b: dự đoán theo ô cho vật nhỏ
├── docs/
│   ├── BAO_CAO.md             # báo cáo đầy đủ
│   ├── KE_HOACH.md            # kế hoạch lập trước khi làm
│   └── img/                   # hình trong báo cáo
├── results/                   # kết quả nhỏ, đưa lên git
│   ├── profile.csv            # mỗi ảnh một dòng: thời tiết, thời điểm, số vật...
│   ├── SPLIT.md, splits/      # kết quả chia tập
│   ├── slices.csv, slices_test/   # lát cắt test
│   ├── NHAT_KY_VONG_LAP.md    # nhật ký từng vòng, từng nhánh
│   ├── so_sanh_vong3.md, so_sanh_holdout.md
│   ├── samples/               # ảnh mẫu 27 tầng
│   └── eval/                  # báo cáo M0; dự đoán *.pkl.gz không đưa lên git
├── models/                    # 4 model cuối (m0, random_r3, targeted_r3, oracle_r3)
├── data/
│   ├── bdd100k/               # ảnh + nhãn gốc BDD100K (không đưa lên git)
│   └── prepared/              # danh sách ảnh, data.yaml, ảnh đã chọn từng vòng
└── runs/                      # toàn bộ lần train (không đưa lên git)
```

## Cài đặt

Đã chạy trên Windows, GPU RTX 5050 8 GB, PyTorch 2.11 (CUDA 12.8), Ultralytics 8.4.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Dữ liệu

BDD100K **không** được đưa lên repo (giấy phép của UC Berkeley chỉ cho phép dùng cho giáo dục và nghiên cứu, và dữ liệu rất nặng). Tải BDD100K Images 100K và file nhãn detection, rồi đặt như sau:

```
data/bdd100k/
├── images_hf/images/100k/train/<thư mục con>/*.jpg
├── images_hf/images/100k/val/<thư mục con>/*.jpg
└── labels/bdd100k_labels_images_train.json
    labels/bdd100k_labels_images_val.json
```

Các file trong `data/prepared/` lưu đường dẫn tuyệt đối tới ảnh (Ultralytics đọc trực tiếp). Sau khi clone hoặc chuyển thư mục, chạy một lần:

```bash
python scripts\relocate_paths.py
```

## Chạy lại từng bước

```bash
# Bước 1: khảo sát
python scripts\step1_profile.py --labels data\bdd100k\labels --images data\bdd100k\images_hf\images\100k --out results
# Bước 2–3: chia tập theo tầng, lát cắt test
python scripts\step2_split.py --profile results\profile.csv --out results
# Bước 4: nhãn YOLO, danh sách ảnh, giấu nhãn pool (chạy lại cho tới khi báo xong)
python scripts\step4_yolo.py --labels data\bdd100k\labels --images data\bdd100k\images_hf\images\100k --splits results\splits --out data\prepared --root-local . --root-for-lists "<đường dẫn tuyệt đối tới repo>"
# Bước 5: train M0 (60 epoch, khoảng 47 phút trên RTX 5050)
python scripts\step5_train_m0.py --name m0_full
# Bước 6: dự đoán và chấm M0 trên test
python scripts\eval_slices.py predict --weights runs\m0_full\weights\best.pt --name m0 --set test
python scripts\eval_slices.py report --set test --names m0
# Bước 7: 3 vòng active learning (điểm yếu chọn sau khi xem phân tích trên dev)
python scripts\al_round.py --round 1 --branches random targeted oracle --weakness rider,motorcycle,bicycle truck,bus
python scripts\al_round.py --round 2 --branches random targeted oracle --weakness rider,motorcycle,bicycle pedestrian
python scripts\al_round.py --round 3 --branches random targeted oracle --weakness pedestrian truck,bus
python scripts\compare_rounds.py --models m0 random_r3 targeted_r3 oracle_r3 --pairs targeted_r3:random_r3 targeted_r3:m0 --set test
# Bước 8: holdout, chấm đúng một lần
python scripts\eval_slices.py predict --weights models\targeted_r3.pt --name targeted_r3 --set holdout
# Bước 9
python scripts\step9a_night_aug.py
python scripts\step9b_tiles.py
```

Các script đều chạy tiếp được nếu bị ngắt: chạy lại đúng lệnh cũ, phần đã xong sẽ được bỏ qua. Train ở chế độ deterministic với seed 42, nên kết quả tái lập được.

## Dùng model cuối

```python
from ultralytics import YOLO
model = YOLO("models/targeted_r3.pt")
model.predict("anh.jpg", imgsz=960, conf=0.25)
```

## Trích dẫn dữ liệu

> Yu, F. et al. *BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning.* CVPR 2020.
