# Hướng dẫn chạy trên PC

Hướng dẫn này đi từ dữ liệu gốc tới kết quả chạy thử quy mô nhỏ. Chạy chính thức trên GPU thuê xem [HUONG_DAN_RUNPOD.md](HUONG_DAN_RUNPOD.md). Mọi lệnh chạy từ thư mục gốc của repo.

## 1. Cài môi trường

**Cách 1: Docker (khuyên dùng).** Cần Docker Desktop có WSL2 và GPU NVIDIA.

```bash
docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu24.04 nvidia-smi   # kiểm tra GPU
cd docker
docker compose up -d --build        # lần đầu tải image khoảng 5–8 GB
```

JupyterLab mở ở http://localhost:8888/?token=m35. Cổng này chỉ nên dùng trên máy cá nhân.

**Cách 2: cài thẳng bằng pip.** Cài PyTorch đúng với CUDA của máy trước, rồi:

```bash
pip install -r requirements.txt
```

## 2. Chuẩn bị dữ liệu

BDD100K không nằm trong repo vì có giấy phép riêng. Tải ảnh 100K và file nhãn gốc, rồi đặt như sau:

```
data/bdd100k/
├── images_hf/images/100k/{train,val}/<thư mục con>/*.jpg
└── labels/bdd100k_labels_images_{train,val}.json
```

```bash
# Khảo sát kho, tạo data/profile.csv (khoảng 3 phút)
python src/survey.py --labels data/bdd100k/labels --images data/bdd100k/images_hf/images/100k --out data
# Chia tập theo 27 tầng
python src/split.py --profile data/profile.csv
# Chép ảnh, đổi nhãn sang YOLO, giấu nhãn pool vào data/prepared/
python src/prepare.py
```

## 3. Chạy thử quy mô nhỏ

Mở `notebooks/chay_thu.ipynb` và chạy từng vòng: đọc phiếu phân tích, chốt 2 điểm yếu, rồi chạy vòng đó. Tập dùng để chạy thử gồm train 700, test 300, val 100 và pool 1.000 ảnh.

Chạy bằng dòng lệnh thì dùng:

```bash
python src/cli.py m0                                             # train M0
python src/cli.py phan-tich --round 1                            # phiếu phân tích trước vòng 1
python src/cli.py chay --round 1 --m2 "L1:xe lớn" "L2:car"       # chạy vòng 1 với điểm yếu đã chốt
python src/cli.py cuoi                                           # sau vòng 3: chấm cuối
```

Thêm `--scale 10` để chạy bản chính thức. `python src/cli.py tat-ca --scale 10 --workers 8` chạy một mạch cả đợt.

## 4. Kết quả nằm ở đâu

| Bản chạy | Bảng kết quả | Model |
|---|---|---|
| Chạy thử (`--scale 1`) | `results/chay-thu/` | `runs/chay-thu/` |
| Chạy chính thức (`--scale 10`) | `results/chinh-thuc/` | `runs/chinh-thuc/` |

Bước nào đã xong thì tự bỏ qua. Nếu bị ngắt, chạy lại đúng lệnh cũ.

> `results/` trong repo đang chứa kết quả thật của nhóm. Muốn chạy lại từ đầu mà không ghi đè, thêm `--variant v2lai` để ghi ra thư mục riêng.

## 5. Kiểm thử

```bash
pip install -r requirements-dev.txt
pytest
```

Bộ test không cần GPU và không cần dữ liệu, xem [KIEM_THU.md](KIEM_THU.md).
