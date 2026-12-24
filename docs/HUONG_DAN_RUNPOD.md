# Hướng dẫn chạy chính thức trên GPU thuê (RunPod)

Gói mang lên: `data/m35_runpod.zip`, tạo ở PC bằng `python src/cli.py dong-goi` sau khi [chuẩn bị dữ liệu](HUONG_DAN_CHAY.md#2-chuẩn-bị-dữ-liệu) (code, cấu hình, notebook, 30.000 ảnh, nhãn; nhãn pool để ẩn).
Notebook: `notebooks/chay_chinh_thuc.ipynb`. Kết quả mang về: `m35_ketqua_chinh-thuc.zip`.

## 1. Thuê pod

| Mục | Chọn | Lý do |
|---|---|---|
| GPU | **RTX 4090 24 GB** (1 GPU) | YOLO11n ảnh 960, batch 16 chỉ cần khoảng 8–10 GB. 4090 nhanh gần bằng A100 với model nhỏ mà rẻ hơn nhiều. Hết 4090 thì lấy RTX A6000 / L40S / RTX 3090 (≥ 24 GB). Không cần H100. |
| Template | **RunPod PyTorch 2.x** (vd `runpod/pytorch:2.x-py3.11-cuda12.x`) | Có sẵn PyTorch + CUDA + JupyterLab, mở sẵn cổng. |
| Cổng (port) | **8888** (HTTP, JupyterLab) và **22** (TCP, SSH) | Template đã mở sẵn cả hai, không phải cấu hình gì thêm. Chỉ cần 8888 để chạy notebook; 22 để dùng SSH/scp nếu thích. |
| Container Disk | 20 GB | Chỉ chứa hệ điều hành + thư viện. |
| Volume Disk | **50 GB**, gắn ở `/workspace` | Dữ liệu (≈ 2 GB nén, giải nén ≈ 2 GB), model, kết quả. Volume giữ lại khi dừng pod. |
| CPU / RAM | ≥ 8 vCPU, ≥ 32 GB RAM | Notebook dùng `WORKERS = 8` tiến trình đọc ảnh. Pod ít vCPU hơn thì giảm `WORKERS` cho bằng số vCPU. |
| Loại | On-Demand (không chọn Spot) | Spot có thể bị thu hồi giữa chừng. Nếu vẫn bị ngắt: chạy lại ô 1 → 4, phần đã xong tự bỏ qua. |

Thời gian dự kiến: M0 khoảng 1–1,5 giờ, mỗi vòng (M2 + M1) khoảng 15–25 phút, chấm cuối khoảng 10 phút → **tổng khoảng 2,5–3,5 giờ**.

## 2. Đưa dữ liệu lên pod

### Cách chính: scp qua cổng 22 (SSH)

Windows 10/11 có sẵn `ssh` và `scp`. Cần làm **trước khi tạo pod**:

1. Tạo khoá SSH trên PC (nếu chưa có `%USERPROFILE%\.ssh\id_ed25519.pub`):
   ```powershell
   ssh-keygen -t ed25519
   ```
   (Enter 3 lần.) In khoá công khai ra để chép: `Get-Content $HOME\.ssh\id_ed25519.pub`
2. RunPod → **Settings → SSH Public Keys** → dán khoá vào, lưu. Sau đó mới tạo pod (khoá được nạp lúc pod khởi động).
3. Tạo pod như mục 1, đảm bảo **Expose TCP Ports** có `22`. Khi pod chạy: **Connect** → mục **SSH over exposed TCP** ghi dạng `ssh root@<IP> -p <CỔNG> -i ~/.ssh/id_ed25519`. Ghi lại `<IP>` và `<CỔNG>` (cổng ngoài, thường không phải 22).
   Lưu ý: dòng `ssh <id>@ssh.runpod.io` (không có IP) **không dùng được cho scp**, phải dùng dòng có IP và cổng.
4. Trên PC, mở PowerShell ở thư mục gốc repo:
   ```powershell
   scp -P <CỔNG> -i $HOME\.ssh\id_ed25519 data\m35_runpod.zip root@<IP>:/workspace/
   ```
   (`-P` viết hoa.) Lần đầu hỏi "Are you sure you want to continue connecting" thì gõ `yes`.
5. Trên pod (JupyterLab → Terminal, hoặc `ssh root@<IP> -p <CỔNG> -i $HOME\.ssh\id_ed25519`):
   ```bash
   cd /workspace && unzip -q m35_runpod.zip -d /workspace/M35 && rm m35_runpod.zip
   ls /workspace/M35        # phải thấy: configs  data  notebooks  src ...
   ```
   Pod không có `unzip` thì dùng: `python -m zipfile -e m35_runpod.zip /workspace/M35`

### Cách 2: runpodctl (không cần khoá SSH)

1. Tải `runpodctl-windows-amd64.exe` ở trang GitHub `runpod/runpodctl` (mục Releases), đổi tên thành `runpodctl.exe`, để vào thư mục `data\`. Trên pod, `runpodctl` có sẵn.
2. Trên PC, mở PowerShell:
   ```powershell
   cd <thư mục repo>\data
   .\runpodctl.exe send m35_runpod.zip
   ```
   Lệnh in ra một mã dạng `1234-chu-chu-chu`. Để cửa sổ này mở cho tới khi truyền xong.
3. Trên pod: mở JupyterLab (nút **Connect → HTTP Service [Port 8888]**) → File → New → Terminal, rồi chạy:
   ```bash
   cd /workspace && runpodctl receive 1234-chu-chu-chu
   unzip -q m35_runpod.zip -d /workspace/M35 && rm m35_runpod.zip
   ls /workspace/M35        # phải thấy: configs  data  notebooks  src ...
   ```
   Pod không có `unzip` thì dùng: `python -m zipfile -e m35_runpod.zip /workspace/M35`

### Dự phòng: Google Drive + gdown

1. Tải `m35_runpod.zip` lên Google Drive, chia sẻ "Bất kỳ ai có đường liên kết", lấy ID file (đoạn giữa `/d/` và `/view`).
2. Trên pod:
   ```bash
   pip install -q gdown && cd /workspace && gdown <ID_FILE>
   unzip -q m35_runpod.zip -d /workspace/M35
   ```
   Xong thì tắt chia sẻ file trên Drive.

## 3. Chạy

Mở `/workspace/M35/notebooks/chay_chinh_thuc.ipynb` trong JupyterLab.

1. **Ô 1** · cấu hình (`SCALE = 10`, `WORKERS = 8`, `TU_CHOT = True`), tự tìm thư mục gốc.
2. **Ô 2** · cài `ultralytics==8.4.235` nếu thiếu, kiểm tra GPU.
3. **Ô 3** · kiểm tra dữ liệu: train 7.000, test 3.000, val 1.000, pool 10.000, val_full 10.000, không thiếu ảnh, nhãn pool lộ = 0. Phải in **DỮ LIỆU OK** mới chạy tiếp.
4. **Ô 4** · chạy cả đợt dưới nền (`src/cli.py tat-ca`). Ô trả về ngay; đóng trình duyệt cũng không sao.
5. **Ô 5** · xem tiến độ (chạy lại bao nhiêu lần cũng được): log, epoch hiện tại, `NHAT_KY.md`.
6. **Ô 6** · đọc `LY_DO_CHOT_VONG_1..3.md`: vì sao nhóm chọn 2 điểm yếu mỗi vòng.
7. **Ô 7** · `KET_QUA.md` và đường dẫn gói kết quả.

Phần B (tùy chọn) trong notebook dùng để chốt tay từng vòng thay cho quy tắc tự động.

## 4. Lấy kết quả về

Bằng scp, trên PC, ở thư mục gốc repo:
```powershell
scp -P <CỔNG> -i $HOME\.ssh\id_ed25519 root@<IP>:/workspace/M35/results/m35_ketqua_chinh-thuc.zip results\
```
Hoặc bằng runpodctl, trên pod (Terminal):
```bash
runpodctl send /workspace/M35/results/m35_ketqua_chinh-thuc.zip
```
Trên PC:
```powershell
cd <thư mục repo>\results
..\data\runpodctl.exe receive <mã>
```
Gói gồm thư mục `out_chinh-thuc` (phiếu phân tích, lý do chốt, nhật ký, bảng chấm, biểu đồ) và `models_chinh-thuc` (best.pt + results.csv của M0 và mọi vòng).

## 5. Dừng pod

Nhận được gói kết quả trên PC rồi thì vào RunPod → Pods → **Stop** (dừng tính tiền GPU; volume vẫn tính phí lưu trữ nhỏ). Không cần giữ nữa thì **Terminate** để xoá luôn volume.
