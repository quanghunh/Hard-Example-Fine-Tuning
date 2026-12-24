# Phiếu phân tích trước vòng 3 · M2 · chạy thử

Model hiện tại: **m2_r2**. Mọi số đo trên **test** (300 ảnh, 5547 vật). Val niêm phong, không dùng ở đây.

## A. Model qua các vòng (test)

| Chỉ số | m0 | m2_r1 | m2_r2 |
|---|---:|---:|---:|
| mAP50 tổng | 40.8 | 41.2 | 43.9 |
| Precision@0,25 | 64.3 | 63.4 | 65.5 |
| Recall@0,25 | 54.5 | 55.9 | 55.0 |
| AP50 nhóm pedestrian | 55.4 | 54.0 | 56.1 |
| AP50 nhóm lớp yếu | 29.0 | 28.1 | 37.2 |
| AP50 nhóm car | 69.0 | 69.9 | 69.3 |
| AP50 nhóm xe lớn | 24.9 | 27.4 | 27.7 |
| AP50 nhóm traffic light | 46.6 | 46.8 | 46.7 |
| AP50 nhóm traffic sign | 47.2 | 48.1 | 49.0 |
| Recall vật nhóm pedestrian | 47.9 | 46.8 | 48.9 |
| Recall vật nhóm lớp yếu | 25.5 | 21.3 | 27.7 |
| Recall vật nhóm car | 64.6 | 65.4 | 64.0 |
| Recall vật nhóm xe lớn | 28.9 | 36.4 | 31.2 |
| Recall vật nhóm traffic light | 44.8 | 46.9 | 46.6 |
| Recall vật nhóm traffic sign | 41.3 | 43.9 | 43.2 |

## B. Điểm yếu đã nhắm ở vòng 2 có giảm không

| Điểm yếu | Lỗi trước | Lỗi sau | Thay đổi | Đã nhắm ở vòng |
|---|---:|---:|---:|---|
| L1 Nhận nhầm lớp × xe lớn | 54 | 55 | +1 (+2%) | 1, 2 |
| L5 Sót vì bị che / cắt mép × pedestrian | 31 | 27 | -4 (-13%) | 2 |

## C. Ảnh chọn ở vòng 2 có trúng không

Hệ số trúng = số lỗi đúng điểm yếu mỗi ảnh (model vòng trước, đếm sau khi mở nhãn) ÷ cùng con số trên test. > 1,5 là trúng; ≈ 1 là không hơn chọn bừa.

| Phần | Ảnh | Lỗi/ảnh (test) | L1×xe lớn | L5×pedestrian |
|---|---:|---:|---:|---:|
| điểm yếu L1×xe lớn | 30 | 11.9 (12.3) | 0.23 / 0.18 (×1.3) | 0.20 / 0.10 (×1.9) |
| điểm yếu L5×pedestrian | 30 | 15.8 (12.3) | 0.07 / 0.18 (×0.4) | 0.30 / 0.10 (×2.9) |
| bất định | 30 | 16.4 (12.3) | 0.23 / 0.18 (×1.3) | 0.17 / 0.10 (×1.6) |
| ngẫu nhiên | 10 | 12.1 (12.3) | 0.10 / 0.18 (×0.6) | – |

Ảnh mới vòng 2: 2197 vật · lớp yếu 26 · truck+bus 75 · pedestrian 288 · ảnh đêm 21 · ảnh đông 33.

## D. Tác dụng phụ: 8 loại lỗi trước / sau

| Loại lỗi | Trước | Sau | Thay đổi |
|---|---:|---:|---:|
| L1 Nhận nhầm lớp | 106 | 93 | -13 |
| L2 Hộp lệch | 721 | 686 | -35 |
| L3 Sót vì rất nhỏ (<16 px) | 665 | 708 | +43 |
| L4 Sót vì nhỏ (16–32 px) | 599 | 638 | +39 |
| L5 Sót vì bị che / cắt mép | 240 | 254 | +14 |
| L6 Sót vì điều kiện khó (đêm, trời xấu) | 54 | 58 | +4 |
| L7 Sót vật rõ (thiếu dữ liệu) | 62 | 61 | -1 |
| L8 Báo vật không có | 1247 | 1100 | -147 |

## E. Xếp hạng điểm yếu (cách mới)

Ưu tiên = Ảnh hưởng (% lỗi vượt) × Sửa được × An toàn. Bị loại nếu < 10 lỗi, không vượt mức chung, hoặc pool có < 2× 30 ảnh cần.

| # | Điểm yếu | Số lỗi | Tỉ lệ nhóm | Lỗi vượt | Ảnh hưởng % | Sửa được | An toàn | Ảnh pool | Lịch sử (lỗi qua các vòng) | Ưu tiên | Ghi chú |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| 1 | L2 Hộp lệch × car ★ | 465 | 15.3% | 90 | 13.3 | 2 | 2 | 781 | 480 → 489 → 465 | 53 |  |
| 2 | L1 Nhận nhầm lớp × xe lớn ★ | 55 | 31.8% | 52 | 7.7 | 3 | 2 | 171 | 62 → 54 → 55 | 46 |  |
| 3 | L3 Sót vì rất nhỏ (<16 px) × traffic sign ★ | 266 | 24.7% | 129 | 19.0 | 1 | 1 | 637 |  | 19 |  |
| 4 | L5 Sót vì bị che / cắt mép × xe lớn | 39 | 22.5% | 31 | 4.6 | 2 | 2 | 171 |  | 18 |  |
| 5 | L3 Sót vì rất nhỏ (<16 px) × traffic light | 219 | 26.0% | 112 | 16.5 | 1 | 1 | 401 |  | 17 |  |
| 6 | L4 Sót vì nhỏ (16–32 px) × pedestrian | 68 | 18.1% | 25 | 3.7 | 1 | 3 | 144 |  | 11 |  |
| 7 | L7 Sót vật rõ (thiếu dữ liệu) × traffic sign | 36 | 3.3% | 24 | 3.6 | 3 | 1 | 637 |  | 11 |  |
| 8 | L7 Sót vật rõ (thiếu dữ liệu) × pedestrian | 12 | 3.2% | 8 | 1.2 | 3 | 3 | 144 |  | 10 |  |
| 9 | L4 Sót vì nhỏ (16–32 px) × traffic sign | 192 | 17.8% | 68 | 10.1 | 1 | 1 | 637 |  | 10 |  |
| 10 | L5 Sót vì bị che / cắt mép × pedestrian | 27 | 7.2% | 10 | 1.4 | 2 | 3 | 144 | 31 → 31 → 27 | 9 |  |
| 11 | L8 Báo vật không có × traffic light | 208 | 24.7% | 41 | 6.1 | 1 | 1 | 401 |  | 6 |  |
| 12 | L2 Hộp lệch × traffic light | 116 | 13.8% | 12 | 1.8 | 2 | 1 | 401 |  | 4 |  |
| 13 | L8 Báo vật không có × traffic sign | 237 | 22.0% | 24 | 3.5 | 1 | 1 | 637 |  | 3 |  |
| 14 | L8 Báo vật không có × xe lớn | 44 | 25.4% | 10 | 1.4 | 1 | 2 | 171 |  | 3 |  |

**3 ứng viên (★):** L2 × car; L1 × xe lớn; L3 × traffic sign

Chốt bằng: `M2_WEAK[r] = [("L1", "xe lớn"), ("L7", "lớp yếu")]` rồi chạy ô vòng r.
