# Stable Frame Extractor

Trích xuất frame ổn định (ít rung, ít nhoè) từ video POV của robot, bằng cách ước lượng chuyển động
camera giữa các frame liên tiếp (Feature Matching + RANSAC) trên ảnh 2D. Chi tiết phương pháp
xem [`BAO_CAO_PHUONG_PHAP.md`](BAO_CAO_PHUONG_PHAP.md).

## Cài đặt

```bash
pip install opencv-python numpy pandas
```

## Chạy nhanh

Chương trình chính có 2 chế độ, chọn bằng `--mode`:

```bash
# interval: mỗi 3s lấy 1 frame ổn định nhất + 1 frame kém nhất (đối chứng), không lọc ngưỡng
python stable_frame_extractor_score.py input.mp4 --mode interval

# threshold: lọc ngưỡng cứng, xuất TOÀN BỘ frame đã phân loại stable/unstable
python stable_frame_extractor_score.py input.mp4 --mode threshold
```

Kết quả mặc định lưu vào thư mục `<tên video không đuôi>_ket_qua/` (vd `input.mp4` → `input_ket_qua/`),
đổi bằng `--out`. Xem toàn bộ tuỳ chọn: `python stable_frame_extractor_score.py --help`.


