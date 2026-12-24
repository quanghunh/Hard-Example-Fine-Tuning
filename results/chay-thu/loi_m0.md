# Phân loại lỗi · m0 · tập test · chạy thử

300 ảnh, 5547 vật (9 lớp). Ở conf ≥ 0.25: tìm đúng 3023, sót 2524 (45.5%), báo nhầm 1149.

## 1. Tám loại lỗi

| Mã | Loại lỗi | Số lỗi | % tổng lỗi | pedestrian | lớp yếu | car | xe lớn | traffic light | traffic sign |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L1 | Nhận nhầm lớp | 103 | 2.8% | 3 | 8 | 12 | 62 | 13 | 5 |
| L2 | Hộp lệch | 709 | 19.3% | 43 | 1 | 480 | 6 | 114 | 65 |
| L3 | Sót vì rất nhỏ (<16 px) | 704 | 19.2% | 29 | 2 | 174 | 2 | 223 | 274 |
| L4 | Sót vì nhỏ (16–32 px) | 625 | 17.0% | 68 | 11 | 242 | 13 | 89 | 202 |
| L5 | Sót vì bị che / cắt mép | 259 | 7.1% | 31 | 12 | 147 | 37 | 6 | 26 |
| L6 | Sót vì điều kiện khó (đêm, trời xấu) | 59 | 1.6% | 12 | 1 | 16 | 0 | 9 | 21 |
| L7 | Sót vật rõ (thiếu dữ liệu) | 65 | 1.8% | 10 | 0 | 2 | 3 | 11 | 39 |
| L8 | Báo vật không có | 1149 | 31.3% | 57 | 10 | 614 | 57 | 176 | 235 |
| | **Số vật mỗi nhóm** | | | 376 | 47 | 3033 | 173 | 842 | 1076 |

**Nhầm lớp nhiều nhất (L1):** truck → car: 36, bus → car: 12, traffic light → traffic sign: 12, truck → bus: 10, car → bus: 7, traffic sign → traffic light: 5

## 2. Xếp hạng điểm yếu

Ảnh hưởng: chia ba theo lỗi vượt (lỗi vượt ≤ 0 → 0 điểm). Đủ ảnh: số ảnh pool model thấy có nhóm đó, so với 30 ảnh cần cho mỗi điểm yếu. Điểm ưu tiên = tích 4 mục (tối đa 81).

| # | Loại lỗi | Nhóm | Số lỗi | Tỉ lệ / số vật nhóm | Lỗi vượt | Ảnh hưởng | Sửa được | Ảnh pool | Đủ ảnh | An toàn | **Ưu tiên** |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | L1 Nhận nhầm lớp | xe lớn | 62 | 35.8% | 59 | 3 | 3 | 301 | 3 | 2 | **54** ✔ |
| 2 | L2 Hộp lệch | car | 480 | 15.8% | 92 | 3 | 2 | 978 | 3 | 2 | **36** ✔ |
| 3 | L5 Sót vì bị che / cắt mép | xe lớn | 37 | 21.4% | 29 | 3 | 2 | 301 | 3 | 2 | **36** |
| 4 | L5 Sót vì bị che / cắt mép | pedestrian | 31 | 8.2% | 13 | 2 | 2 | 247 | 3 | 3 | **36** |
| 5 | L1 Nhận nhầm lớp | lớp yếu | 8 | 17.0% | 7 | 2 | 3 | 51 | 2 | 3 | **36** |
| 6 | L7 Sót vật rõ (thiếu dữ liệu) | traffic sign | 39 | 3.6% | 26 | 3 | 3 | 800 | 3 | 1 | **27** |
| 7 | L4 Sót vì nhỏ (16–32 px) | pedestrian | 68 | 18.1% | 26 | 3 | 1 | 247 | 3 | 3 | **27** |
| 8 | L7 Sót vật rõ (thiếu dữ liệu) | pedestrian | 10 | 2.7% | 6 | 1 | 3 | 247 | 3 | 3 | **27** |
| 9 | L5 Sót vì bị che / cắt mép | lớp yếu | 12 | 25.5% | 10 | 2 | 2 | 51 | 2 | 3 | **24** |
| 10 | L6 Sót vì điều kiện khó (đêm, trời xấu) | pedestrian | 12 | 3.2% | 8 | 2 | 2 | 86 | 2 | 3 | **24** |
| 11 | L8 Báo vật không có | xe lớn | 57 | 32.9% | 21 | 3 | 1 | 301 | 3 | 2 | **18** |
| 12 | L7 Sót vật rõ (thiếu dữ liệu) | xe lớn | 3 | 1.7% | 1 | 1 | 3 | 301 | 3 | 2 | **18** |
| 13 | L6 Sót vì điều kiện khó (đêm, trời xấu) | traffic sign | 21 | 2.0% | 10 | 2 | 2 | 400 | 3 | 1 | **12** |
| 14 | L2 Hộp lệch | traffic light | 114 | 13.5% | 6 | 2 | 2 | 503 | 3 | 1 | **12** |
| 15 | L4 Sót vì nhỏ (16–32 px) | lớp yếu | 11 | 23.4% | 6 | 2 | 1 | 51 | 2 | 3 | **12** |

**Điểm yếu được chọn:** L1 × xe lớn; L2 × car (tự động)
