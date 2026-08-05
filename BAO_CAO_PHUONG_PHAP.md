# Stable Frame Extractor — Báo cáo phương pháp

Báo cáo chương trình `stable_frame_extractor_score.py` (version 2). 

Slide báo cáo bổ sung công thức, visualize:
```
https://docs.google.com/presentation/d/1WcIH8xu7eBvwVXDLfZvzddUH4FwGSDWrH0Rm44rKKl8/edit?usp=sharing
```

**Bài toán:** từ video POV của robot (rung, đôi khi nhoè), tìm ra những frame **ổn định** (camera gần
như đứng yên) và **đủ nét** để dùng tiếp (ví dụ dựng bản đồ, nhận diện vật thể).

**Cách tiếp cận:** Uớc lượng chuyển động camera thuần từ ảnh, bằng
Feature Matching + RANSAC giữa 2 frame liên tiếp.

```
Frame(t-1), Frame(t)
      │
      ▼
Phát hiện feature (ORB)  →  Khớp điểm (BFMatcher + Lowe's ratio test)
      │
      ▼
Ước lượng affine transform (RANSAC)  →  Phân rã: Translation / Rotation / Scale
      │
      ▼
Đo độ nét (Laplacian variance)
      │
      ▼
So với ngưỡng đã chốt (translation/rotation/scale: Otsu; sharpness: rolling-baseline)
      │
      ▼
   STABLE  /  UNSTABLE
```

Chương trình có **2 chế độ xuất kết quả** (Mục 6) dùng chung toàn bộ phần đo đạc và ngưỡng ở trên.

---

## 2. Ước lượng chuyển động camera

**Ý nghĩa:** đo camera đã di chuyển bao nhiêu giữa 2 frame liên tiếp, tách thành 3 thành phần độc lập
(tịnh tiến, xoay, zoom) thay vì 1 con số gộp.

**Các bước** (`CameraMotionEstimator.estimate`):

1. **Phát hiện feature:** ORB (mặc định, `max_features=1000`) trên ảnh đã resize còn `960px` chiều
   rộng (tăng tốc, không ảnh hưởng ảnh xuất ra — ảnh lưu vẫn full-resolution).
2. **Khớp điểm:** `BFMatcher` (Hamming distance cho ORB) kiểu KNN (`k=2`), lọc bằng **Lowe's ratio
   test**: giữ khớp `m` nếu khoảng cách tốt nhất nhỏ hơn đáng kể so với khoảng cách tốt nhì —

   ```
   giữ m  nếu  distance(m) < 0.75 × distance(n)      (m = khớp tốt nhất, n = khớp tốt nhì)
   ```

   Cần tối thiểu 6 khớp qua được bước này (`n_good`), nếu không coi như ước lượng thất bại.
3. **RANSAC affine:** `cv2.estimateAffinePartial2D(..., ransacReprojThreshold=3.0)` — tìm 1 phép biến
   đổi **similarity** (tịnh tiến + xoay + zoom đồng nhất, không co giãn lệch trục) khớp với nhiều điểm
   nhất, loại các khớp sai/vật thể động (outlier). Số điểm đồng thuận = `n_inliers`.
4. **Phân rã ma trận affine 2×3:**

   ```
   M = [ s·cosθ   -s·sinθ   tx ]
       [ s·sinθ    s·cosθ   ty ]

   scale       = √(a² + c²)              (a=M[0,0], c=M[1,0])
   rotation    = atan2(c, a)             (độ)
   translation = √(tx² + ty²)            (pixel)
   ```

Nếu bất kỳ bước nào thất bại (quá ít feature, quá ít khớp, RANSAC không hội tụ) → gán phạt nặng
(`translation=1e6, rotation=180°, scale=2.0`) để frame đó chắc chắn bị xếp loại UNSTABLE, không làm vỡ
pipeline.

`n_good` (số khớp qua Lowe's ratio test, **trước** RANSAC) được lưu riêng — tách bạch 2 nguyên nhân
"chuyển động lớn" thường bị gộp làm một: ít ứng viên khớp (do texture/ánh sáng cảnh) so với nhiều
outlier trong số ứng viên khớp (do rung/vật thể động).

---

## 3. Đo độ nét (chống nhoè)

**Ý nghĩa:** ảnh nét có nhiều cạnh sắc → đạo hàm bậc 2 (Laplacian) biến thiên mạnh → phương sai cao.

```
sharpness = Var( Laplacian(ảnh xám) )
```

Giá trị càng cao càng nét. Chỉ đo trên kênh xám, không cần phép biến đổi màu nào khác.

---

## 4. Điểm số tổng hợp (motion_score / stability_score)

**Ý nghĩa:** dùng để **xếp hạng tương đối** giữa các frame trong 1 đoạn video (chế độ interval, §6) —
khác với ngưỡng cứng ở §5 (dùng để phân loại tuyệt đối).

Mỗi đại lượng được chuẩn hoá min-max về `[0,1]` **trong phạm vi video đang xử lý**:

```
normalize(x) = (x − min(x)) / (max(x) − min(x))
```

```
motion_score      = w_t · norm(translation) + w_r · norm(|rotation|) + w_s · norm(|scale−1|)
stability_score    = w_sh · norm(sharpness) − motion_score
```

Trọng số mặc định: `w_t=1.0, w_r=1.0, w_s=0.5, w_sh=1.0` (scale đóng góp nhẹ hơn vì thường biến thiên
cùng chiều với translation — xem ma trận correlation, tương quan 0.85). `stability_score` càng cao =
càng đứng yên **và** càng nét.

---

## 5. Ngưỡng phân loại ổn định (STABLE / UNSTABLE)

Một frame được gắn nhãn **STABLE** khi đạt ĐỒNG THỜI cả 4 điều kiện (`is_frame_stable`):

```
translation ≤ max_translation
|rotation|  ≤ max_rotation
|scale − 1| ≤ scale_tol
sharpness   ≥ sharp_thresh(frame)
```

3 ngưỡng đầu là hằng số cho cả video; ngưỡng sharpness **khác nhau theo từng frame** (§5.2).

### 5.1 Translation / Rotation / Scale — Otsu (log-space)

**Ý nghĩa:** mỗi đại lượng không có "giá trị đúng" khách quan để so — Otsu tìm điểm gãy tự nhiên trong
chính phân phối của nó, tách "phần lớn frame gần như đứng yên" khỏi "đuôi frame đang chuyển động", mà
không cần biết trước khái niệm "ổn định".

**Công thức:** với histogram `N` bin (tâm bin `cᵢ`, xác suất `pᵢ`), chọn ngưỡng tại bin `k` tối đa hoá
phương sai GIỮA 2 lớp:

```
w₀(k) = Σ_{i≤k} pᵢ                      w₁(k) = 1 − w₀(k)
μ₀(k) = (Σ_{i≤k} pᵢ·cᵢ) / w₀(k)          μ₁(k) = (μ_T − Σ_{i≤k} pᵢ·cᵢ) / w₁(k)

σ²between(k) = w₀(k)·w₁(k)·(μ₀(k) − μ₁(k))²

k* = argmax_k σ²between(k)   →   ngưỡng = c_{k*}
```

Chạy trên `log1p(x)` rồi map ngược bằng `expm1` (cả 3 đại lượng lệch phải mạnh — log1p nén đuôi dài,
giúp Otsu phân giải đúng vùng giá trị nhỏ nơi đa số frame tập trung). Đã kiểm chứng ổn định trên 4 video
độc lập trước khi chốt (dao động 1.3–2.3 lần giữa các video, không lệch hệ thống).

**Ngưỡng cuối cùng:**

| Tiêu chí | Giá trị |
|---|---|
| Translation | 2.63 px |
| \|Rotation\| | 0.27° |
| \|Scale − 1\| | 0.018 |

### 5.2 Sharpness — rolling-baseline theo thời gian

**Ý nghĩa:** Laplacian variance đo "có bao nhiêu cạnh", không đo "cạnh có nét hay không" — 1 bức tường
trơn ít texture vẫn cho sharpness thấp dù ảnh hoàn toàn nét. Ngưỡng cố định cho cả video sẽ nhầm vùng ít
texture với ảnh nhoè thật. Giải pháp: so mỗi frame với baseline lấy từ CHÍNH các frame lân cận về thời
gian, baseline tự trôi theo khu vực camera đang đi qua.

**Công thức** (`compute_rolling_sharp_thresh`), với mỗi frame `i` (theo chỉ số frame thật, không phải
vị trí trong danh sách):

```
baseline[i] = median( sharpness[j] : |index[j] − index[i]| ≤ w )      (W = 2w+1)
sharp_thresh[i] = baseline[i] × ratio
```

**Tham số mặc định:** `W = 72` frame (~2.4s @30fps), `ratio = 0.5`. `W` được chọn sao cho lớn hơn thời
lượng 1 đợt rung/nhoè thật (để không bị chính đoạn nhoè kéo lệch baseline của nó) nhưng nhỏ hơn thời
gian camera lưu lại 1 khu vực texture (để bám kịp lúc cảnh đổi vùng).

---

## 6. Hai chế độ vận hành (`--mode`)

Cả 2 chế độ dùng chung phần đo đạc (§2–§4) và ngưỡng (§5); khác nhau ở cách CHỌN frame để xuất ra ảnh.

| | `--mode interval` (mặc định) | `--mode threshold` |
|---|---|---|
| Có lọc ngưỡng cứng? | Không | Có (`is_frame_stable`) |
| Cách chọn | Mỗi đoạn `--interval` giây (mặc định 3s): lấy `--per-interval` frame điểm `stability_score` cao nhất + 1 frame thấp nhất (đối chứng) | Không lấy mẫu theo đoạn — xuất **toàn bộ** frame đã đo |
| Nhãn | Tên file `stable_`/`unstable_` = thứ hạng tương đối trong đoạn | Tên file `stable_`/`unstable_` = kết quả lọc ngưỡng thật |
| Thư mục xuất | `<out>/interval_mode/` | `<out>/threshold_mode/` |

Cả 2 chế độ đều ghi `metrics_report.csv` (đủ 4 chỉ số raw + `sharp_thresh` + điểm số cho mọi frame đã
đo) và có thể xuất thêm video debug (`--debug-video`) overlay điểm số theo thời gian thực.

### Ví dụ chạy lệnh

Thư mục output mặc định (`--out`) = `<tên video không đuôi>_ket_qua` (vd `input.mp4` →
`input_ket_qua/`) — có thể ghi đè bằng `--out <thư mục khác>`.

**`--mode interval`** — mỗi 3s lấy 1 frame ổn định nhất + 1 frame kém nhất (đối chứng), không lọc ngưỡng:

```bash
python stable_frame_extractor_score.py input.mp4 --mode interval
```

Tuỳ biến: mỗi 5s lấy 3 frame ổn định nhất, cách nhau tối thiểu 10 frame —

```bash
python stable_frame_extractor_score.py input.mp4 --mode interval --interval 5 --per-interval 3 --min-gap 10
```

Biến thể top-N toàn video (tắt chia đoạn) —

```bash
python stable_frame_extractor_score.py input.mp4 --mode interval --interval 0 --top 30
```

**`--mode threshold`** — lọc ngưỡng cứng, xuất toàn bộ frame đã phân loại stable/unstable:

```bash
python stable_frame_extractor_score.py input.mp4 --mode threshold
```

Tuỳ biến ngưỡng hoặc bỏ bớt frame khi đo cho video dài —

```bash
python stable_frame_extractor_score.py input.mp4 --mode threshold \
    --max-translation 2.63 --max-rotation 0.27 --scale-tol 0.018 --every 3
```

### Các tuỳ chọn bổ sung (dùng chung cho cả 2 chế độ)

| Cờ | Tác dụng | Mặc định |
|---|---|---|
| `--debug-video` | Xuất thêm 1 video (`<out>/debug_video.mp4`): mọi frame đã đo, overlay điểm số xanh/đỏ theo thời gian thực — tiện tua xem toàn bộ video thay vì lật từng ảnh | Tắt (không xuất, vì nặng) |
| `--no-unstable` | Không xuất ảnh nhóm unstable — `interval`: bỏ frame kém nhất mỗi đoạn; `threshold`: chỉ lưu ảnh nhóm đạt ngưỡng, bỏ nhóm không đạt (đỡ tốn dung lượng đáng kể ở `threshold` vì mode này vốn xuất mọi frame) | Tắt (mặc định xuất cả 2 nhóm để đối chứng trực quan) |
| `--no-overlay` | Tắt khối text translation/rotation/scale/motion/sharpness + nhãn STABLE/UNSTABLE chèn lên ảnh — ảnh xuất ra là frame gốc thuần | Tắt (mặc định có chèn) |

Ví dụ — chế độ `interval`, chỉ lấy frame ổn định nhất mỗi đoạn, ảnh sạch không chữ, kèm video debug:

```bash
python stable_frame_extractor_score.py input.mp4 --mode interval \
    --no-unstable --no-overlay --debug-video
```

Ví dụ — chế độ `threshold`, chỉ xuất ảnh nhóm đạt ngưỡng (bỏ hẳn nhóm unstable để tiết kiệm dung lượng):

```bash
python stable_frame_extractor_score.py input.mp4 --mode threshold --no-unstable
```

Lưu ý: dù dùng `--no-unstable`, số liệu thống kê (bao nhiêu frame đạt/không đạt) vẫn được in ra console
và ghi đủ trong `metrics_report.csv` — chỉ ảnh của nhóm unstable là không được lưu ra đĩa.

---

## 7. Bảng tham số mặc định

| Tham số | Giá trị | Ý nghĩa |
|---|---|---|
| `--out` | `<tên video>_ket_qua` | Thư mục gốc xuất kết quả (tự đặt theo tên video) |
| `--detector` | orb | Bộ phát hiện feature |
| `--max-features` | 1000 | Số feature tối đa mỗi frame |
| Lowe's ratio | 0.75 | Ngưỡng lọc khớp điểm tốt |
| RANSAC reproj threshold | 3.0 px | Sai số tối đa để 1 điểm được tính là inlier |
| `--max-translation` | 2.63 px | Ngưỡng Otsu |
| `--max-rotation` | 0.27° | Ngưỡng Otsu |
| `--scale-tol` | 0.018 | Ngưỡng Otsu |
| `--sharp-window` | 72 frame | Cửa sổ rolling-baseline sharpness |
| `--sharp-ratio` | 0.5 | Hệ số nhân baseline cục bộ |
| `--interval` | 3.0 s | [interval mode] Độ dài mỗi đoạn |
| `--per-interval` | 1 | [interval mode] Số frame ổn định nhất/đoạn |
| `--no-unstable` | Tắt (mặc định xuất) | Không lưu ảnh nhóm unstable ở cả 2 chế độ |
| `--no-overlay` | Tắt (mặc định có chèn) | Không chèn khối text điểm số lên ảnh xuất ra |
| `--debug-video` | Tắt (mặc định không xuất) | Xuất thêm video overlay điểm số theo thời gian thực |
