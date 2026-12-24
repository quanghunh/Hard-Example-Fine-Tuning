# Phiếu phân tích trước vòng 2 · M2 · chạy chính thức

Model hiện tại: **m2_r1**. Mọi số đo trên **test** (3000 ảnh, 55252 vật). Val niêm phong, không dùng ở đây.

## A. Model qua các vòng (test)

| Chỉ số | m0 | m2_r1 |
|---|---:|---:|
| mAP50 tổng | 46.8 | 47.2 |
| Precision@0,25 | 69.0 | 68.7 |
| Recall@0,25 | 63.1 | 63.6 |
| AP50 nhóm pedestrian | 54.6 | 55.0 |
| AP50 nhóm lớp yếu | 26.4 | 26.3 |
| AP50 nhóm car | 76.2 | 76.5 |
| AP50 nhóm xe lớn | 46.7 | 47.8 |
| AP50 nhóm traffic light | 58.3 | 58.8 |
| AP50 nhóm traffic sign | 59.7 | 60.1 |
| Recall vật nhóm pedestrian | 49.2 | 47.5 |
| Recall vật nhóm lớp yếu | 27.1 | 26.3 |
| Recall vật nhóm car | 70.1 | 70.8 |
| Recall vật nhóm xe lớn | 47.3 | 47.4 |
| Recall vật nhóm traffic light | 59.0 | 60.4 |
| Recall vật nhóm traffic sign | 56.2 | 56.3 |

## B. Điểm yếu đã nhắm ở vòng 1 có giảm không

| Điểm yếu | Lỗi trước | Lỗi sau | Thay đổi | Đã nhắm ở vòng |
|---|---:|---:|---:|---|
| L1 Nhận nhầm lớp × xe lớn | 397 | 404 | +7 (+2%) | 1 |
| L2 Hộp lệch × car | 3878 | 4003 | +125 (+3%) | 1 |

## C. Ảnh chọn ở vòng 1 có trúng không

Hệ số trúng = số lỗi đúng điểm yếu mỗi ảnh (model vòng trước, đếm sau khi mở nhãn) ÷ cùng con số trên test. > 1,5 là trúng; ≈ 1 là không hơn chọn bừa.

| Phần | Ảnh | Lỗi/ảnh (test) | L1×xe lớn | L2×car |
|---|---:|---:|---:|---:|
| điểm yếu L1×xe lớn | 300 | 12.8 (10.5) | 0.31 / 0.13 (×2.3) | 1.08 / 1.29 (×0.8) |
| điểm yếu L2×car | 300 | 16.5 (10.5) | 0.19 / 0.13 (×1.4) | 3.50 / 1.29 (×2.7) |
| bất định | 300 | 15.6 (10.5) | 0.14 / 0.13 (×1.0) | 1.15 / 1.29 (×0.9) |
| ngẫu nhiên | 100 | 10.3 (10.5) | 0.11 / 0.13 (×0.8) | 1.17 / 1.29 (×0.9) |

Ảnh mới vòng 1: 23828 vật · lớp yếu 351 · truck+bus 964 · pedestrian 2239 · ảnh đêm 202 · ảnh đông 393.

## D. Tác dụng phụ: 8 loại lỗi trước / sau

| Loại lỗi | Trước | Sau | Thay đổi |
|---|---:|---:|---:|
| L1 Nhận nhầm lớp | 770 | 768 | -2 |
| L2 Hộp lệch | 6131 | 6254 | +123 |
| L3 Sót vì rất nhỏ (<16 px) | 5576 | 5405 | -171 |
| L4 Sót vì nhỏ (16–32 px) | 5199 | 5038 | -161 |
| L5 Sót vì bị che / cắt mép | 2052 | 2011 | -41 |
| L6 Sót vì điều kiện khó (đêm, trời xấu) | 400 | 371 | -29 |
| L7 Sót vật rõ (thiếu dữ liệu) | 265 | 280 | +15 |
| L8 Báo vật không có | 11114 | 11408 | +294 |

## E. Xếp hạng điểm yếu (cách mới)

Ưu tiên = Ảnh hưởng (% lỗi vượt) × Sửa được × An toàn. Bị loại nếu < 30 lỗi, không vượt mức chung, pool có < 2× 300 ảnh cần, đã nhắm ≥ 2 vòng mà lỗi không giảm ≥ 5%, hoặc vòng trước chọn không trúng (< ×1,5) và lỗi không giảm.

| # | Điểm yếu | Số lỗi | Tỉ lệ nhóm | Lỗi vượt | Ảnh hưởng % | Sửa được | An toàn | Ảnh pool | Lịch sử (lỗi qua các vòng) | Ưu tiên | Ghi chú |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| 1 | L2 Hộp lệch × car ★ | 4003 | 13.2% | 574 | 10.1 | 2 | 2 | 8851 | 3878 → 4003 | 41 |  |
| 2 | L1 Nhận nhầm lớp × xe lớn ★ | 404 | 23.0% | 380 | 6.7 | 3 | 2 | 2450 | 397 → 404 | 40 |  |
| 3 | L4 Sót vì nhỏ (16–32 px) × pedestrian ★ | 829 | 20.2% | 455 | 8.0 | 1 | 3 | 2170 |  | 24 | vật nhỏ: thêm ảnh ít tác dụng |
| 4 | L5 Sót vì bị che / cắt mép × pedestrian | 322 | 7.9% | 173 | 3.0 | 2 | 3 | 2170 |  | 18 |  |
| 5 | L3 Sót vì rất nhỏ (<16 px) × traffic sign | 1940 | 18.6% | 920 | 16.2 | 1 | 1 | 7440 |  | 16 | vật nhỏ: thêm ảnh ít tác dụng |
| 6 | L5 Sót vì bị che / cắt mép × xe lớn | 283 | 16.1% | 219 | 3.9 | 2 | 2 | 2450 |  | 15 |  |
| 7 | L8 Báo vật không có × traffic light | 2408 | 29.9% | 743 | 13.1 | 1 | 1 | 5030 |  | 13 |  |
| 8 | L3 Sót vì rất nhỏ (<16 px) × traffic light | 1390 | 17.2% | 601 | 10.6 | 1 | 1 | 5030 |  | 11 | vật nhỏ: thêm ảnh ít tác dụng |
| 9 | L4 Sót vì nhỏ (16–32 px) × traffic sign | 1421 | 13.6% | 471 | 8.3 | 1 | 1 | 7440 |  | 8 | vật nhỏ: thêm ảnh ít tác dụng |
| 10 | L8 Báo vật không có × traffic sign | 2550 | 24.5% | 398 | 7.0 | 1 | 1 | 7440 |  | 7 |  |
| 11 | L2 Hộp lệch × traffic light | 1110 | 13.8% | 197 | 3.5 | 2 | 1 | 5030 |  | 7 |  |
| 12 | L6 Sót vì điều kiện khó (đêm, trời xấu) × pedestrian | 91 | 2.2% | 63 | 1.1 | 2 | 3 | 775 |  | 7 |  |
| 13 | L7 Sót vật rõ (thiếu dữ liệu) × traffic sign | 149 | 1.4% | 96 | 1.7 | 3 | 1 | 7440 |  | 5 |  |
| 14 | L7 Sót vật rõ (thiếu dữ liệu) × pedestrian | 52 | 1.3% | 31 | 0.6 | 3 | 3 | 2170 |  | 5 |  |

**3 ứng viên (★):** L2 × car; L1 × xe lớn; L4 × pedestrian

## F. Đề xuất chốt

**Nhóm đề xuất:** L2 × car; L1 × xe lớn (lý do: `LY_DO_CHOT_VONG_2.md`).

Chạy theo đề xuất: `python src/cli.py chay --round 2 --tu-chot`. Chốt khác: `python src/cli.py chay --round 2 --m2 "L2:car" "L1:xe lớn"`.
