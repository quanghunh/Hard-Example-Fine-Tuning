# Phân loại lỗi · m1_r1 · tập test · chạy chính thức

3000 ảnh, 55252 vật (9 lớp). Ở conf ≥ 0.25: tìm đúng 34599, sót 20653 (37.4%), báo nhầm 10801.

## 1. Tám loại lỗi

| Mã | Loại lỗi | Số lỗi | % tổng lỗi | pedestrian | lớp yếu | car | xe lớn | traffic light | traffic sign |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L1 | Nhận nhầm lớp | 724 | 2.3% | 46 | 73 | 104 | 389 | 43 | 69 |
| L2 | Hộp lệch | 6102 | 19.4% | 420 | 34 | 3890 | 52 | 1098 | 608 |
| L3 | Sót vì rất nhỏ (<16 px) | 5687 | 18.1% | 379 | 44 | 1757 | 32 | 1477 | 1998 |
| L4 | Sót vì nhỏ (16–32 px) | 5393 | 17.1% | 838 | 118 | 2249 | 145 | 560 | 1483 |
| L5 | Sót vì bị che / cắt mép | 2070 | 6.6% | 327 | 152 | 1069 | 274 | 29 | 219 |
| L6 | Sót vì điều kiện khó (đêm, trời xấu) | 404 | 1.3% | 98 | 17 | 98 | 6 | 34 | 151 |
| L7 | Sót vật rõ (thiếu dữ liệu) | 273 | 0.9% | 47 | 11 | 16 | 6 | 45 | 148 |
| L8 | Báo vật không có | 10801 | 34.3% | 720 | 107 | 4962 | 395 | 2293 | 2324 |
| | **Số vật mỗi nhóm** | | | 4101 | 613 | 30295 | 1754 | 8066 | 10423 |

**Nhầm lớp nhiều nhất (L1):** truck → car: 247, bus → truck: 53, traffic sign → traffic light: 52, car → truck: 50, bus → car: 49, truck → bus: 36

## 2. Xếp hạng điểm yếu

Ảnh hưởng: chia ba theo lỗi vượt (lỗi vượt ≤ 0 → 0 điểm). Đủ ảnh: số ảnh pool model thấy có nhóm đó, so với 300 ảnh cần cho mỗi điểm yếu. Điểm ưu tiên = tích 4 mục (tối đa 81).

| # | Loại lỗi | Nhóm | Số lỗi | Tỉ lệ / số vật nhóm | Lỗi vượt | Ảnh hưởng | Sửa được | Ảnh pool | Đủ ảnh | An toàn | **Ưu tiên** |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | L1 Nhận nhầm lớp | xe lớn | 389 | 22.2% | 366 | 3 | 3 | 2405 | 3 | 2 | **54** ✔ |
| 2 | L2 Hộp lệch | car | 3890 | 12.8% | 544 | 3 | 2 | 8844 | 3 | 2 | **36** ✔ |
| 3 | L5 Sót vì bị che / cắt mép | pedestrian | 327 | 8.0% | 173 | 2 | 2 | 2194 | 3 | 3 | **36** |
| 4 | L4 Sót vì nhỏ (16–32 px) | pedestrian | 838 | 20.4% | 438 | 3 | 1 | 2194 | 3 | 3 | **27** |
| 5 | L7 Sót vật rõ (thiếu dữ liệu) | pedestrian | 47 | 1.1% | 27 | 1 | 3 | 2194 | 3 | 3 | **27** |
| 6 | L5 Sót vì bị che / cắt mép | xe lớn | 274 | 15.6% | 208 | 2 | 2 | 2405 | 3 | 2 | **24** |
| 7 | L5 Sót vì bị che / cắt mép | lớp yếu | 152 | 24.8% | 129 | 2 | 2 | 436 | 2 | 3 | **24** |
| 8 | L6 Sót vì điều kiện khó (đêm, trời xấu) | pedestrian | 98 | 2.4% | 68 | 2 | 2 | 784 | 2 | 3 | **24** |
| 9 | L7 Sót vật rõ (thiếu dữ liệu) | traffic sign | 148 | 1.4% | 96 | 2 | 3 | 7353 | 3 | 1 | **18** |
| 10 | L1 Nhận nhầm lớp | lớp yếu | 73 | 11.9% | 65 | 1 | 3 | 436 | 2 | 3 | **18** |
| 11 | L7 Sót vật rõ (thiếu dữ liệu) | lớp yếu | 11 | 1.8% | 8 | 1 | 3 | 436 | 2 | 3 | **18** |
| 12 | L2 Hộp lệch | traffic light | 1098 | 13.6% | 207 | 2 | 2 | 4986 | 3 | 1 | **12** |
| 13 | L6 Sót vì điều kiện khó (đêm, trời xấu) | traffic sign | 151 | 1.4% | 75 | 2 | 2 | 3761 | 3 | 1 | **12** |
| 14 | L3 Sót vì rất nhỏ (<16 px) | traffic sign | 1998 | 19.2% | 925 | 3 | 1 | 7353 | 3 | 1 | **9** |
| 15 | L8 Báo vật không có | traffic light | 2293 | 28.4% | 716 | 3 | 1 | 4986 | 3 | 1 | **9** |

**Điểm yếu được chọn:** L1 × xe lớn; L2 × car (tự động)
