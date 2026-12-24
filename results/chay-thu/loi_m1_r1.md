# Phân loại lỗi · m1_r1 · tập test · chạy thử

300 ảnh, 5547 vật (9 lớp). Ở conf ≥ 0.25: tìm đúng 3308, sót 2239 (40.4%), báo nhầm 2092.

## 1. Tám loại lỗi

| Mã | Loại lỗi | Số lỗi | % tổng lỗi | pedestrian | lớp yếu | car | xe lớn | traffic light | traffic sign |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L1 | Nhận nhầm lớp | 108 | 2.5% | 3 | 6 | 13 | 57 | 16 | 13 |
| L2 | Hộp lệch | 729 | 16.8% | 43 | 0 | 482 | 6 | 125 | 73 |
| L3 | Sót vì rất nhỏ (<16 px) | 601 | 13.9% | 29 | 2 | 144 | 2 | 182 | 242 |
| L4 | Sót vì nhỏ (16–32 px) | 504 | 11.6% | 69 | 11 | 195 | 12 | 60 | 157 |
| L5 | Sót vì bị che / cắt mép | 200 | 4.6% | 20 | 14 | 109 | 27 | 5 | 25 |
| L6 | Sót vì điều kiện khó (đêm, trời xấu) | 49 | 1.1% | 11 | 0 | 12 | 0 | 6 | 20 |
| L7 | Sót vật rõ (thiếu dữ liệu) | 48 | 1.1% | 9 | 0 | 2 | 2 | 7 | 28 |
| L8 | Báo vật không có | 2092 | 48.3% | 120 | 15 | 1015 | 89 | 400 | 453 |
| | **Số vật mỗi nhóm** | | | 376 | 47 | 3033 | 173 | 842 | 1076 |

**Nhầm lớp nhiều nhất (L1):** truck → car: 38, traffic light → traffic sign: 15, traffic sign → traffic light: 13, bus → car: 11, bus → truck: 7, car → truck: 6

## 2. Xếp hạng điểm yếu

Ảnh hưởng: chia ba theo lỗi vượt (lỗi vượt ≤ 0 → 0 điểm). Đủ ảnh: số ảnh pool model thấy có nhóm đó, so với 30 ảnh cần cho mỗi điểm yếu. Điểm ưu tiên = tích 4 mục (tối đa 81).

| # | Loại lỗi | Nhóm | Số lỗi | Tỉ lệ / số vật nhóm | Lỗi vượt | Ảnh hưởng | Sửa được | Ảnh pool | Đủ ảnh | An toàn | **Ưu tiên** |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | L1 Nhận nhầm lớp | xe lớn | 57 | 32.9% | 54 | 3 | 3 | 291 | 3 | 2 | **54** ✔ |
| 2 | L2 Hộp lệch | car | 482 | 15.9% | 83 | 3 | 2 | 882 | 3 | 2 | **36** ✔ |
| 3 | L7 Sót vật rõ (thiếu dữ liệu) | pedestrian | 9 | 2.4% | 6 | 1 | 3 | 247 | 3 | 3 | **27** |
| 4 | L5 Sót vì bị che / cắt mép | xe lớn | 27 | 15.6% | 21 | 2 | 2 | 291 | 3 | 2 | **24** |
| 5 | L5 Sót vì bị che / cắt mép | lớp yếu | 14 | 29.8% | 12 | 2 | 2 | 45 | 2 | 3 | **24** |
| 6 | L4 Sót vì nhỏ (16–32 px) | pedestrian | 69 | 18.4% | 35 | 2 | 1 | 247 | 3 | 3 | **18** |
| 7 | L7 Sót vật rõ (thiếu dữ liệu) | traffic sign | 28 | 2.6% | 19 | 2 | 3 | 771 | 3 | 1 | **18** |
| 8 | L6 Sót vì điều kiện khó (đêm, trời xấu) | pedestrian | 11 | 2.9% | 8 | 1 | 2 | 97 | 3 | 3 | **18** |
| 9 | L5 Sót vì bị che / cắt mép | pedestrian | 20 | 5.3% | 6 | 1 | 2 | 247 | 3 | 3 | **18** |
| 10 | L1 Nhận nhầm lớp | lớp yếu | 6 | 12.8% | 5 | 1 | 3 | 45 | 2 | 3 | **18** |
| 11 | L7 Sót vật rõ (thiếu dữ liệu) | xe lớn | 2 | 1.2% | 1 | 1 | 3 | 291 | 3 | 2 | **18** |
| 12 | L8 Báo vật không có | xe lớn | 89 | 51.4% | 24 | 2 | 1 | 291 | 3 | 2 | **12** |
| 13 | L2 Hộp lệch | traffic light | 125 | 14.8% | 14 | 2 | 2 | 529 | 3 | 1 | **12** |
| 14 | L6 Sót vì điều kiện khó (đêm, trời xấu) | traffic sign | 20 | 1.9% | 10 | 2 | 2 | 405 | 3 | 1 | **12** |
| 15 | L3 Sót vì rất nhỏ (<16 px) | traffic sign | 242 | 22.5% | 125 | 3 | 1 | 771 | 3 | 1 | **9** |

**Điểm yếu được chọn:** L1 × xe lớn; L2 × car (tự động)
