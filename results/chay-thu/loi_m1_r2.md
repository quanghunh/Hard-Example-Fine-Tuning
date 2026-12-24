# Phân loại lỗi · m1_r2 · tập test · chạy thử

300 ảnh, 5547 vật (9 lớp). Ở conf ≥ 0.25: tìm đúng 3074, sót 2473 (44.6%), báo nhầm 1279.

## 1. Tám loại lỗi

| Mã | Loại lỗi | Số lỗi | % tổng lỗi | pedestrian | lớp yếu | car | xe lớn | traffic light | traffic sign |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L1 | Nhận nhầm lớp | 89 | 2.4% | 2 | 9 | 9 | 53 | 8 | 8 |
| L2 | Hộp lệch | 694 | 18.5% | 42 | 1 | 459 | 3 | 126 | 63 |
| L3 | Sót vì rất nhỏ (<16 px) | 685 | 18.3% | 30 | 2 | 192 | 2 | 203 | 256 |
| L4 | Sót vì nhỏ (16–32 px) | 627 | 16.7% | 70 | 11 | 268 | 16 | 74 | 188 |
| L5 | Sót vì bị che / cắt mép | 252 | 6.7% | 31 | 13 | 133 | 36 | 6 | 33 |
| L6 | Sót vì điều kiện khó (đêm, trời xấu) | 65 | 1.7% | 12 | 1 | 17 | 0 | 9 | 26 |
| L7 | Sót vật rõ (thiếu dữ liệu) | 61 | 1.6% | 13 | 0 | 2 | 2 | 6 | 38 |
| L8 | Báo vật không có | 1279 | 34.1% | 69 | 7 | 611 | 40 | 274 | 278 |
| | **Số vật mỗi nhóm** | | | 376 | 47 | 3033 | 173 | 842 | 1076 |

**Nhầm lớp nhiều nhất (L1):** truck → car: 32, bus → car: 16, traffic sign → traffic light: 8, traffic light → traffic sign: 7, rider → pedestrian: 6, bus → truck: 5

## 2. Xếp hạng điểm yếu

Ảnh hưởng: chia ba theo lỗi vượt (lỗi vượt ≤ 0 → 0 điểm). Đủ ảnh: số ảnh pool model thấy có nhóm đó, so với 30 ảnh cần cho mỗi điểm yếu. Điểm ưu tiên = tích 4 mục (tối đa 81).

| # | Loại lỗi | Nhóm | Số lỗi | Tỉ lệ / số vật nhóm | Lỗi vượt | Ảnh hưởng | Sửa được | Ảnh pool | Đủ ảnh | An toàn | **Ưu tiên** |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | L1 Nhận nhầm lớp | xe lớn | 53 | 30.6% | 50 | 3 | 3 | 180 | 3 | 2 | **54** ✔ |
| 2 | L2 Hộp lệch | car | 459 | 15.1% | 80 | 3 | 2 | 779 | 3 | 2 | **36** ✔ |
| 3 | L5 Sót vì bị che / cắt mép | pedestrian | 31 | 8.2% | 14 | 2 | 2 | 180 | 3 | 3 | **36** |
| 4 | L7 Sót vật rõ (thiếu dữ liệu) | pedestrian | 13 | 3.5% | 9 | 1 | 3 | 180 | 3 | 3 | **27** |
| 5 | L5 Sót vì bị che / cắt mép | xe lớn | 36 | 20.8% | 28 | 2 | 2 | 180 | 3 | 2 | **24** |
| 6 | L5 Sót vì bị che / cắt mép | lớp yếu | 13 | 27.7% | 11 | 2 | 2 | 35 | 2 | 3 | **24** |
| 7 | L4 Sót vì nhỏ (16–32 px) | pedestrian | 70 | 18.6% | 27 | 2 | 1 | 180 | 3 | 3 | **18** |
| 8 | L7 Sót vật rõ (thiếu dữ liệu) | traffic sign | 38 | 3.5% | 26 | 2 | 3 | 643 | 3 | 1 | **18** |
| 9 | L1 Nhận nhầm lớp | lớp yếu | 9 | 19.1% | 8 | 1 | 3 | 35 | 2 | 3 | **18** |
| 10 | L7 Sót vật rõ (thiếu dữ liệu) | xe lớn | 2 | 1.2% | 0 | 1 | 3 | 180 | 3 | 2 | **18** |
| 11 | L2 Hộp lệch | traffic light | 126 | 15.0% | 21 | 2 | 2 | 422 | 3 | 1 | **12** |
| 12 | L6 Sót vì điều kiện khó (đêm, trời xấu) | traffic sign | 26 | 2.4% | 13 | 2 | 2 | 340 | 3 | 1 | **12** |
| 13 | L6 Sót vì điều kiện khó (đêm, trời xấu) | pedestrian | 12 | 3.2% | 8 | 1 | 2 | 66 | 2 | 3 | **12** |
| 14 | L3 Sót vì rất nhỏ (<16 px) | traffic sign | 256 | 23.8% | 123 | 3 | 1 | 643 | 3 | 1 | **9** |
| 15 | L3 Sót vì rất nhỏ (<16 px) | traffic light | 203 | 24.1% | 99 | 3 | 1 | 422 | 3 | 1 | **9** |

**Điểm yếu được chọn:** L1 × xe lớn; L2 × car (tự động)
