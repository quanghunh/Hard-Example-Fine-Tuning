
## M0 · chạy chính thức
- 60 epoch, tốt nhất epoch 42: test mAP50 42.6% · mAP50-95 23.3% (44 phút)

### Vòng 1 · M2 · Nhóm chốt: L1 × xe lớn; L2 × car (lý do: LY_DO_CHOT_VONG_1.md)

### Vòng 1 · M2 · 23:52 12/12
- Điểm yếu (Nhóm chốt): L1 × xe lớn; L2 × car
- Thành phần: {'điểm yếu L1×xe lớn': 300, 'điểm yếu L2×car': 300, 'bất định': 300, 'ngẫu nhiên': 100}
- Hệ số trúng: L1×xe lớn: ×2.3; L2×car: ×2.7
- 1000 ảnh mới có: 23828 vật; lớp yếu 351 (xe máy 56, rider 101, xe đạp 194); truck 657, bus 307, pedestrian 2239; ảnh đêm 202, trời xấu 168, ảnh đông 393 · chọn mất 37s
- Fine-tune 1000 mới + 1500 cũ = 2500 ảnh, 12 epoch: test mAP50 43.3% (epoch 8) · tổng 5 phút

### Vòng 1 · M1 · 23:57 12/12
- Điểm yếu (tự động): L1 × xe lớn; L2 × car
- Thành phần: {'điểm yếu L1×xe lớn': 300, 'điểm yếu L2×car': 300, 'bất định': 300, 'ngẫu nhiên': 100}
- Hệ số trúng: L1×xe lớn: ×2.6; L2×car: ×2.8
- 1000 ảnh mới có: 23569 vật; lớp yếu 335 (xe máy 62, rider 97, xe đạp 176); truck 766, bus 343, pedestrian 2300; ảnh đêm 199, trời xấu 163, ảnh đông 387 · chọn mất 37s
- Fine-tune 1000 mới + 0 cũ = 1000 ảnh, 12 epoch: test mAP50 43.2% (epoch 8) · tổng 4 phút

### Vòng 2 · M2 · Nhóm chốt: L2 × car; L1 × xe lớn (lý do: LY_DO_CHOT_VONG_2.md)

### Vòng 2 · M2 · 00:05 13/12
- Điểm yếu (Nhóm chốt): L2 × car; L1 × xe lớn
- Thành phần: {'điểm yếu L2×car': 300, 'điểm yếu L1×xe lớn': 300, 'bất định': 300, 'ngẫu nhiên': 100}
- Hệ số trúng: L2×car: ×2.2; L1×xe lớn: ×2.0
- 1000 ảnh mới có: 22352 vật; lớp yếu 316 (xe máy 35, rider 101, xe đạp 180); truck 594, bus 252, pedestrian 2119; ảnh đêm 257, trời xấu 178, ảnh đông 342 · chọn mất 38s
- Fine-tune 1000 mới + 1500 cũ = 2500 ảnh, 12 epoch: test mAP50 43.3% (epoch 8) · tổng 5 phút

### Vòng 2 · M1 · 00:13 13/12
- Điểm yếu (tự động): L1 × xe lớn; L2 × car
- Thành phần: {'điểm yếu L1×xe lớn': 300, 'điểm yếu L2×car': 300, 'bất định': 300, 'ngẫu nhiên': 100}
- Hệ số trúng: L1×xe lớn: ×2.1; L2×car: ×2.1
- 1000 ảnh mới có: 22233 vật; lớp yếu 315 (xe máy 30, rider 98, xe đạp 187); truck 705, bus 263, pedestrian 2067; ảnh đêm 233, trời xấu 179, ảnh đông 319 · chọn mất 196s
- Fine-tune 1000 mới + 0 cũ = 1000 ảnh, 12 epoch: test mAP50 42.9% (epoch 9) · tổng 6 phút

### Vòng 3 · M2 · Nhóm chốt: L4 × pedestrian; L5 × xe lớn (lý do: LY_DO_CHOT_VONG_3.md)

### Vòng 3 · M2 · 00:20 13/12
- Điểm yếu (Nhóm chốt): L4 × pedestrian; L5 × xe lớn
- Thành phần: {'điểm yếu L4×pedestrian': 300, 'điểm yếu L5×xe lớn': 300, 'bất định': 300, 'ngẫu nhiên': 100}
- Hệ số trúng: L4×pedestrian: ×3.0; L5×xe lớn: ×2.7
- 1000 ảnh mới có: 19732 vật; lớp yếu 383 (xe máy 63, rider 102, xe đạp 218); truck 670, bus 254, pedestrian 2877; ảnh đêm 275, trời xấu 154, ảnh đông 248 · chọn mất 35s
- Fine-tune 1000 mới + 1500 cũ = 2500 ảnh, 12 epoch: test mAP50 43.6% (epoch 8) · tổng 5 phút

### Vòng 3 · M1 · 00:28 13/12
- Điểm yếu (tự động): L1 × xe lớn; L2 × car
- Thành phần: {'điểm yếu L1×xe lớn': 300, 'điểm yếu L2×car': 300, 'bất định': 300, 'ngẫu nhiên': 100}
- Hệ số trúng: L1×xe lớn: ×1.9; L2×car: ×2.0
- 1000 ảnh mới có: 21645 vật; lớp yếu 318 (xe máy 56, rider 86, xe đạp 176); truck 628, bus 237, pedestrian 1927; ảnh đêm 294, trời xấu 173, ảnh đông 318 · chọn mất 163s
- Fine-tune 1000 mới + 0 cũ = 1000 ảnh, 12 epoch: test mAP50 43.3% (epoch 9) · tổng 6 phút
