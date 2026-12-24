# Phân loại lỗi · m1_r2 · tập test · chạy chính thức

3000 ảnh, 55252 vật (9 lớp). Ở conf ≥ 0.25: tìm đúng 34573, sót 20679 (37.4%), báo nhầm 10720.

## 1. Tám loại lỗi

| Mã | Loại lỗi | Số lỗi | % tổng lỗi | pedestrian | lớp yếu | car | xe lớn | traffic light | traffic sign |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L1 | Nhận nhầm lớp | 757 | 2.4% | 58 | 73 | 113 | 392 | 45 | 76 |
| L2 | Hộp lệch | 6039 | 19.2% | 444 | 31 | 3869 | 47 | 1065 | 583 |
| L3 | Sót vì rất nhỏ (<16 px) | 5749 | 18.3% | 372 | 44 | 1708 | 32 | 1528 | 2065 |
| L4 | Sót vì nhỏ (16–32 px) | 5313 | 16.9% | 807 | 124 | 2136 | 138 | 576 | 1532 |
| L5 | Sót vì bị che / cắt mép | 2110 | 6.7% | 319 | 153 | 1077 | 300 | 36 | 225 |
| L6 | Sót vì điều kiện khó (đêm, trời xấu) | 414 | 1.3% | 102 | 12 | 100 | 11 | 42 | 147 |
| L7 | Sót vật rõ (thiếu dữ liệu) | 297 | 0.9% | 57 | 10 | 16 | 7 | 51 | 156 |
| L8 | Báo vật không có | 10720 | 34.1% | 703 | 136 | 5192 | 343 | 2099 | 2247 |
| | **Số vật mỗi nhóm** | | | 4101 | 613 | 30295 | 1754 | 8066 | 10423 |

**Nhầm lớp nhiều nhất (L1):** truck → car: 236, bus → truck: 73, car → truck: 67, traffic sign → traffic light: 61, bus → car: 56, traffic light → traffic sign: 37

## 2. Xếp hạng điểm yếu

Ảnh hưởng: chia ba theo lỗi vượt (lỗi vượt ≤ 0 → 0 điểm). Đủ ảnh: số ảnh pool model thấy có nhóm đó, so với 300 ảnh cần cho mỗi điểm yếu. Điểm ưu tiên = tích 4 mục (tối đa 81).

| # | Loại lỗi | Nhóm | Số lỗi | Tỉ lệ / số vật nhóm | Lỗi vượt | Ảnh hưởng | Sửa được | Ảnh pool | Đủ ảnh | An toàn | **Ưu tiên** |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | L1 Nhận nhầm lớp | xe lớn | 392 | 22.3% | 368 | 3 | 3 | 1900 | 3 | 2 | **54** ✔ |
| 2 | L2 Hộp lệch | car | 3869 | 12.8% | 558 | 3 | 2 | 7846 | 3 | 2 | **36** ✔ |
| 3 | L5 Sót vì bị che / cắt mép | xe lớn | 300 | 17.1% | 233 | 3 | 2 | 1900 | 3 | 2 | **36** |
| 4 | L5 Sót vì bị che / cắt mép | pedestrian | 319 | 7.8% | 162 | 2 | 2 | 1874 | 3 | 3 | **36** |
| 5 | L4 Sót vì nhỏ (16–32 px) | pedestrian | 807 | 19.7% | 413 | 3 | 1 | 1874 | 3 | 3 | **27** |
| 6 | L7 Sót vật rõ (thiếu dữ liệu) | pedestrian | 57 | 1.4% | 35 | 1 | 3 | 1874 | 3 | 3 | **27** |
| 7 | L1 Nhận nhầm lớp | pedestrian | 58 | 1.4% | 2 | 1 | 3 | 1874 | 3 | 3 | **27** |
| 8 | L5 Sót vì bị che / cắt mép | lớp yếu | 153 | 25.0% | 130 | 2 | 2 | 404 | 2 | 3 | **24** |
| 9 | L6 Sót vì điều kiện khó (đêm, trời xấu) | pedestrian | 102 | 2.5% | 71 | 2 | 2 | 686 | 2 | 3 | **24** |
| 10 | L7 Sót vật rõ (thiếu dữ liệu) | traffic sign | 156 | 1.5% | 100 | 2 | 3 | 6489 | 3 | 1 | **18** |
| 11 | L1 Nhận nhầm lớp | lớp yếu | 73 | 11.9% | 65 | 1 | 3 | 404 | 2 | 3 | **18** |
| 12 | L7 Sót vật rõ (thiếu dữ liệu) | lớp yếu | 10 | 1.6% | 7 | 1 | 3 | 404 | 2 | 3 | **18** |
| 13 | L2 Hộp lệch | traffic light | 1065 | 13.2% | 183 | 2 | 2 | 4357 | 3 | 1 | **12** |
| 14 | L6 Sót vì điều kiện khó (đêm, trời xấu) | traffic sign | 147 | 1.4% | 69 | 2 | 2 | 3458 | 3 | 1 | **12** |
| 15 | L4 Sót vì nhỏ (16–32 px) | lớp yếu | 124 | 20.2% | 65 | 2 | 1 | 404 | 2 | 3 | **12** |

**Điểm yếu được chọn:** L1 × xe lớn; L2 × car (tự động)
