# Phân loại lỗi · m0 · tập test · chạy chính thức

3000 ảnh, 55252 vật (9 lớp). Ở conf ≥ 0.25: tìm đúng 34859, sót 20393 (36.9%), báo nhầm 11114.

## 1. Tám loại lỗi

| Mã | Loại lỗi | Số lỗi | % tổng lỗi | pedestrian | lớp yếu | car | xe lớn | traffic light | traffic sign |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L1 | Nhận nhầm lớp | 770 | 2.4% | 50 | 88 | 112 | 397 | 47 | 76 |
| L2 | Hộp lệch | 6131 | 19.5% | 444 | 35 | 3878 | 41 | 1091 | 642 |
| L3 | Sót vì rất nhỏ (<16 px) | 5576 | 17.7% | 374 | 44 | 1729 | 31 | 1472 | 1926 |
| L4 | Sót vì nhỏ (16–32 px) | 5199 | 16.5% | 774 | 116 | 2152 | 145 | 589 | 1423 |
| L5 | Sót vì bị che / cắt mép | 2052 | 6.5% | 305 | 138 | 1074 | 294 | 27 | 214 |
| L6 | Sót vì điều kiện khó (đêm, trời xấu) | 400 | 1.3% | 96 | 14 | 93 | 10 | 38 | 149 |
| L7 | Sót vật rõ (thiếu dữ liệu) | 265 | 0.8% | 42 | 12 | 19 | 7 | 46 | 139 |
| L8 | Báo vật không có | 11114 | 35.3% | 863 | 121 | 4958 | 346 | 2165 | 2661 |
| | **Số vật mỗi nhóm** | | | 4101 | 613 | 30295 | 1754 | 8066 | 10423 |

**Nhầm lớp nhiều nhất (L1):** truck → car: 240, car → truck: 70, bus → truck: 70, traffic sign → traffic light: 60, bus → car: 55, traffic light → traffic sign: 39

## 2. Xếp hạng điểm yếu

Ảnh hưởng: chia ba theo lỗi vượt (lỗi vượt ≤ 0 → 0 điểm). Đủ ảnh: số ảnh pool model thấy có nhóm đó, so với 300 ảnh cần cho mỗi điểm yếu. Điểm ưu tiên = tích 4 mục (tối đa 81).

| # | Loại lỗi | Nhóm | Số lỗi | Tỉ lệ / số vật nhóm | Lỗi vượt | Ảnh hưởng | Sửa được | Ảnh pool | Đủ ảnh | An toàn | **Ưu tiên** |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | L1 Nhận nhầm lớp | xe lớn | 397 | 22.6% | 373 | 3 | 3 | 2870 | 3 | 2 | **54** ✔ |
| 2 | L2 Hộp lệch | car | 3878 | 12.8% | 516 | 3 | 2 | 9816 | 3 | 2 | **36** ✔ |
| 3 | L5 Sót vì bị che / cắt mép | pedestrian | 305 | 7.4% | 153 | 2 | 2 | 2611 | 3 | 3 | **36** |
| 4 | L1 Nhận nhầm lớp | lớp yếu | 88 | 14.4% | 79 | 2 | 3 | 589 | 2 | 3 | **36** |
| 5 | L4 Sót vì nhỏ (16–32 px) | pedestrian | 774 | 18.9% | 388 | 3 | 1 | 2611 | 3 | 3 | **27** |
| 6 | L7 Sót vật rõ (thiếu dữ liệu) | pedestrian | 42 | 1.0% | 22 | 1 | 3 | 2611 | 3 | 3 | **27** |
| 7 | L5 Sót vì bị che / cắt mép | xe lớn | 294 | 16.8% | 229 | 2 | 2 | 2870 | 3 | 2 | **24** |
| 8 | L5 Sót vì bị che / cắt mép | lớp yếu | 138 | 22.5% | 115 | 2 | 2 | 589 | 2 | 3 | **24** |
| 9 | L7 Sót vật rõ (thiếu dữ liệu) | traffic sign | 139 | 1.3% | 89 | 2 | 3 | 8285 | 3 | 1 | **18** |
| 10 | L6 Sót vì điều kiện khó (đêm, trời xấu) | pedestrian | 96 | 2.3% | 66 | 1 | 2 | 914 | 3 | 3 | **18** |
| 11 | L7 Sót vật rõ (thiếu dữ liệu) | lớp yếu | 12 | 2.0% | 9 | 1 | 3 | 589 | 2 | 3 | **18** |
| 12 | L2 Hộp lệch | traffic light | 1091 | 13.5% | 196 | 2 | 2 | 5658 | 3 | 1 | **12** |
| 13 | L6 Sót vì điều kiện khó (đêm, trời xấu) | traffic sign | 149 | 1.4% | 74 | 2 | 2 | 4057 | 3 | 1 | **12** |
| 14 | L3 Sót vì rất nhỏ (<16 px) | traffic sign | 1926 | 18.5% | 874 | 3 | 1 | 8285 | 3 | 1 | **9** |
| 15 | L3 Sót vì rất nhỏ (<16 px) | traffic light | 1472 | 18.2% | 658 | 3 | 1 | 5658 | 3 | 1 | **9** |

**Điểm yếu được chọn:** L1 × xe lớn; L2 × car (tự động)
