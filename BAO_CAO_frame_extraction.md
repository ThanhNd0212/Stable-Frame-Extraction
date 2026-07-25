# Báo cáo: Chương trình Trích xuất Frame Ổn định từ POV Video của Humanoid Robot

**File chương trình:** [`stable_frame_extractor.py`](stable_frame_extractor.py)
**Link ảnh đã trích xuất**
```
https://drive.google.com/drive/folders/1wKDIedLgJLnCW7U5tVx5Qibj4z2cawZW?usp=sharing
```
- Mỗi 3s trích xuất 1 frame ổn định nhất (stable) và một điểm bất ổn định nhất (unstable)
**Mục tiêu:** Từ video POV (point-of-view) thu được từ tầm nhìn của humanoid robot, tự động trích xuất những frame **ổn định nhất** — ít rung (motion blur do camera dịch chuyển) và ít nhoè (defocus/blur).

---

## 0. Hướng dẫn sử dụng

### 0.1. Yêu cầu môi trường

```bash
pip install opencv-python numpy
```

- Python ≥ 3.10 · OpenCV 4.12.0 · NumPy 1.26.4 (đã kiểm thử).

### 0.2. Chạy nhanh

```bash
# Mặc định: cứ mỗi 3 giây lấy 1 frame ổn định nhất
python stable_frame_extractor.py Full_B2_Patrol.mp4 --out stable_frames
```

Kết quả trong thư mục `--out`:
- Các ảnh `stable_XXX_fYYYYYY_tZZZZ.ZZs.jpg` (full-resolution) — đặt tên theo hạng, số frame, mốc thời gian.
- `metrics_report.csv` — số đo chi tiết từng frame (translation, rotation, scale, sharpness, điểm) để kiểm chứng và tinh chỉnh ngưỡng.

> **Windows/PowerShell:** để xuống dòng dùng dấu backtick `` ` `` (không phải `\` như bash), hoặc viết lệnh trên một dòng.

### 0.3. Tham số dòng lệnh

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `video` (bắt buộc) | — | Đường dẫn video đầu vào |
| `--out` | `stable_frames` | Thư mục xuất frame + báo cáo |
| `--interval` | `3.0` | Độ dài mỗi đoạn thời gian (giây) để lấy frame. Đặt `0` để tắt, chuyển sang chế độ top-N toàn video |
| `--per-interval` | `1` | Số frame ổn định nhất lấy trong **mỗi** đoạn thời gian |
| `--min-gap` | `0` | Khoảng cách frame tối thiểu giữa các frame được chọn (tránh chọn ảnh gần trùng) |
| `--top` | `30` | (Chỉ khi `--interval 0`) số frame ổn định nhất lấy trên toàn video |
| `--every` | `1` | Chỉ xét mỗi N frame để tăng tốc (chuyển động giữa frame liền kề vốn nhỏ) |
| `--detector` | `orb` | Bộ phát hiện đặc trưng: `orb` (nhanh) hoặc `sift` (chính xác hơn) |
| `--max-features` | `1000` | Số đặc trưng tối đa mỗi frame |
| `--use-threshold` | tắt | Bật lọc ngưỡng cứng trước khi chọn (loại thẳng frame rung/nhoè) |
| `--max-translation` | `3.0` | (Ngưỡng cứng) dịch chuyển tối đa cho phép, pixel |
| `--max-rotation` | `1.0` | (Ngưỡng cứng) góc xoay tối đa cho phép, độ |
| `--scale-tol` | `0.03` | (Ngưỡng cứng) sai lệch scale tối đa quanh 1.0 |

### 0.4. Các tình huống thường dùng

```bash
# Mỗi 5 giây lấy 3 frame ổn định nhất, cách nhau tối thiểu 10 frame
python stable_frame_extractor.py video.mp4 --interval 5 --per-interval 3 --min-gap 10

# Video dài: xét mỗi 2 frame cho nhanh, dùng SIFT khi cảnh nghèo đặc trưng
python stable_frame_extractor.py video.mp4 --every 2 --detector sift

# Chỉ giữ frame gần như đứng yên tuyệt đối (lọc ngưỡng cứng)
python stable_frame_extractor.py video.mp4 --use-threshold \
    --max-translation 2 --max-rotation 0.5 --scale-tol 0.02

# Bỏ chế độ theo giây: lấy 30 frame ổn định nhất toàn video
python stable_frame_extractor.py video.mp4 --interval 0 --top 30 --min-gap 15
```

---

## 1. Bài toán và ý tưởng cốt lõi

Camera gắn trên đầu robot rung liên tục khi robot di chuyển (bước chân, xoay đầu, mất thăng bằng). Rung camera gây ra hai vấn đề cho các tác vụ downstream (gán nhãn, huấn luyện model, SLAM, reconstruction):

1. **Motion blur** — ảnh bị kéo vệt khi camera dịch trong lúc phơi sáng.
2. **Sai lệch hình học giữa các frame** — khó ghép nối, khó theo dõi vật thể.

**Ý tưởng:** Một frame được coi là *ổn định* nếu tại thời điểm đó camera **gần như đứng yên** so với frame liền trước. Ta không đo trực tiếp "độ rung" của phần cứng, mà **suy ra chuyển động của camera từ chính nội dung ảnh** bằng thị giác máy tính:

```
Camera rung
     │
     ▼
Feature điểm ảnh (ORB/SIFT)      ← đặc trưng bất biến, bám vào vật thể tĩnh
     │
     ▼
Tìm affine transform giữa 2 frame  ← ánh xạ hình học frame(t-1) → frame(t)
     │
     ▼
Phân rã: Translation / Rotation / Scale
     │
     ▼
Translation≈0, Rotation≈0, Scale≈1  →  camera đứng yên  →  frame ổn định
     │
     └─ (kết hợp) Độ nét Laplacian cao  →  frame không bị nhoè
```

---

## 2. Vì sao chọn Feature Matching + Homography để ước lượng chuyển động?

### 2.1. Tại sao dùng đặc trưng (feature) chứ không so sánh pixel trực tiếp?

So sánh pixel thô (ví dụ hiệu tuyệt đối giữa 2 frame) **nhầm lẫn** giữa hai nguyên nhân hoàn toàn khác nhau:
- Camera rung (điều ta cần phát hiện).
- Vật thể trong cảnh chuyển động, thay đổi ánh sáng, nhiễu cảm biến (điều ta cần bỏ qua).

Đặc trưng cục bộ (keypoint) bám vào các **góc/cạnh có kết cấu** của vật thể tĩnh trong môi trường. Khi khớp đặc trưng giữa hai frame, ta đo được **vật thể tĩnh đã "dịch" bao nhiêu trên ảnh** — đó chính là chuyển động biểu kiến của camera, đúng đại lượng cần đo.

### 2.2. Tại sao ORB là mặc định, SIFT là tuỳ chọn?

| Tiêu chí | ORB (mặc định) | SIFT (tuỳ chọn) |
|---|---|---|
| Tốc độ | Rất nhanh (nhị phân, Hamming) | Chậm hơn ~5–10× |
| Độ chính xác | Tốt cho phần lớn cảnh | Bền hơn với thay đổi scale/sáng lớn |
| Phù hợp | Xử lý hàng nghìn frame | Cảnh khó, ít texture |

Video POV robot thường có **hàng trăm–nghìn frame**, nên tốc độ là ưu tiên → ORB mặc định. Cho phép chuyển `--detector sift` khi cảnh nghèo đặc trưng.

### 2.3. Vì sao dùng `estimateAffinePartial2D` chứ không phải Homography đầy đủ (8 bậc tự do)?

Đây là lựa chọn quan trọng. OpenCV có sẵn `findHomography` (8 DOF, mô hình phối cảnh đầy đủ), nhưng chương trình dùng **`estimateAffinePartial2D`** — mô hình *similarity transform* 4 bậc tự do:

$$
\begin{bmatrix} x' \\ y' \end{bmatrix} =
s\begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}
\begin{bmatrix} x \\ y \end{bmatrix} +
\begin{bmatrix} t_x \\ t_y \end{bmatrix}
$$

Lý do:

1. **Đúng 4 đại lượng ta quan tâm và không thừa.** Similarity transform mã hoá **chính xác** translation $(t_x, t_y)$, rotation $\theta$ và scale đồng nhất $s$ — 3 tiêu chí ổn định của đề bài. Homography đầy đủ còn thêm shear và biến dạng phối cảnh, khó phân rã ra ý nghĩa vật lý "rung" rõ ràng.

2. **Ít tham số → ổn định số học hơn.** Ước lượng 4 tham số cần ít điểm khớp và ít nhạy nhiễu hơn so với ước lượng 8 tham số. Với chuyển động camera **nhỏ giữa 2 frame liên tiếp** (25–30 fps), biến dạng phối cảnh gần như không đáng kể → dùng mô hình phức tạp chỉ làm tăng phương sai ước lượng (overfit vào nhiễu).

3. **Giả định hợp lý với rung tần số cao.** Giữa hai frame cách nhau ~40 ms, rung của robot chủ yếu biểu hiện thành **tịnh tiến + xoay nhẹ**, không phải thay đổi góc nhìn lớn.

### 2.4. Vì sao dùng RANSAC và Lowe's ratio test?

Cảnh POV luôn có **vật thể động** (người đi qua, tay robot, vật rơi) và **match sai**. Nếu để các điểm này chi phối, ước lượng chuyển động camera sẽ sai.

- **Lowe's ratio test (0.75):** loại match mơ hồ — chỉ giữ match mà điểm gần nhất *rõ ràng* tốt hơn điểm gần nhì (khoảng cách < 0.75× điểm nhì). Loại phần lớn match rác ngay từ đầu.
- **RANSAC (ngưỡng reproject 3.0 px):** tìm mô hình được **đa số điểm tĩnh** đồng thuận, tự động loại outlier (vật thể động, match sai còn sót). Số điểm đồng thuận (`inliers`) cũng được ghi lại như chỉ báo độ tin cậy.

---

## 3. Ba tiêu chí quyết định độ ổn định — và vì sao chọn chúng

Sau khi có ma trận affine 2×3, chương trình **phân rã** thành ba đại lượng có ý nghĩa vật lý ([code](stable_frame_extractor.py#L128-L130)):

```python
scale       = sqrt(a² + c²)          # tỉ lệ zoom
rotation    = degrees(atan2(c, a))   # góc xoay
translation = hypot(tx, ty)          # độ dịch (pixel)
```

### 3.1. Translation ≈ 0 — *tiêu chí quan trọng nhất*

- **Ý nghĩa vật lý:** camera tịnh tiến (lắc trái/phải, gật lên/xuống) là biểu hiện rung phổ biến và trực tiếp nhất khi robot bước đi.
- **Vì sao là chỉ báo blur mạnh nhất:** motion blur tỉ lệ thuận với quãng đường ảnh dịch trong thời gian phơi sáng. Translation lớn giữa 2 frame ⇒ trong lúc phơi sáng ảnh cũng đang dịch ⇒ **gần như chắc chắn bị nhoè do chuyển động**.
- **Đơn vị:** pixel. Được tính bằng độ dài vector dịch chuyển $\sqrt{t_x^2 + t_y^2}$ để gộp cả hai chiều thành một con số.

### 3.2. Rotation ≈ 0

- **Ý nghĩa vật lý:** đầu robot nghiêng/xoay quanh trục quang → toàn khung hình xoay. Rất đặc trưng khi robot mất thăng bằng hoặc quay đầu.
- **Vì sao cần riêng, không gộp vào translation:** xoay gây blur **không đồng đều** — vùng rìa ảnh dịch nhiều hơn tâm. Một frame có thể translation nhỏ nhưng vẫn xoay mạnh; phải đo tách biệt mới bắt được.
- **Đơn vị:** độ. Dùng `atan2(c, a)` để lấy góc xoay từ ma trận, giữ đúng dấu (trái/phải).

### 3.3. Scale ≈ 1

- **Ý nghĩa vật lý:** camera tiến/lùi theo trục quang (robot chồm người tới, lùi lại) làm cảnh phóng to/thu nhỏ. Scale = 1.0 nghĩa là khoảng cách tới cảnh không đổi.
- **Vì sao trọng số thấp hơn (0.5):** với video POV, thay đổi scale giữa 2 frame liên tiếp thường **nhỏ và ít gây blur** hơn translation/rotation. Nó vẫn là tín hiệu bất ổn định (đặc biệt phát hiện robot đang lao tới) nhưng ảnh hưởng tới chất lượng ảnh nhẹ hơn → cho trọng số bằng một nửa.
- **Cách đo:** độ lệch $|s - 1|$; scale = 0.9 và 1.1 đều lệch 0.1.

---

## 3bis. Phương pháp và thư viện cụ thể dùng để đo & chấm điểm ba tiêu chí

Toàn bộ pipeline chỉ dựa trên **hai thư viện**:

| Thư viện | Phiên bản (đã kiểm thử) | Vai trò |
|---|---|---|
| **OpenCV** (`cv2`) | 4.12.0 | Phát hiện & khớp đặc trưng, ước lượng transform, đo độ nét, đọc/ghi video-ảnh |
| **NumPy** (`numpy`) | 1.26.4 | Xử lý mảng, chuẩn hoá min-max, tính median, đại số vector |

Ngoài ra dùng module chuẩn của Python: `math` (lượng giác phân rã ma trận), `csv` (xuất báo cáo), `argparse`, `dataclasses`.

### 3bis.1. Chuỗi phương pháp để **đo** ba tiêu chí (từ 2 frame → 3 con số)

| Bước | Phương pháp | Hàm thư viện cụ thể | Tham số then chốt | Đầu ra |
|---|---|---|---|---|
| 1. Chuyển xám | Grayscale hoá để phát hiện đặc trưng | `cv2.cvtColor(..., cv2.COLOR_BGR2GRAY)` | — | ảnh xám |
| 2. Phát hiện đặc trưng | ORB (mặc định) hoặc SIFT | `cv2.ORB_create(nfeatures=1000)` / `cv2.SIFT_create(nfeatures=1000)` | `nfeatures=1000` | keypoints + descriptor |
| 3. Trích descriptor | Tính đặc trưng tại keypoint | `detector.detectAndCompute(gray, None)` | — | mảng descriptor |
| 4. Khớp đặc trưng | Brute-force + KNN (k=2) | `cv2.BFMatcher(norm)` → `.knnMatch(des1, des2, k=2)` | `NORM_HAMMING` cho ORB, `NORM_L2` cho SIFT | cặp match ứng viên |
| 5. Lọc match tốt | **Lowe's ratio test** | (tự viết, so `m.distance < 0.75·n.distance`) | ngưỡng tỉ lệ **0.75** | danh sách match tin cậy |
| 6. Ước lượng transform | **Similarity transform (4 DOF) + RANSAC** | `cv2.estimateAffinePartial2D(pts1, pts2, method=cv2.RANSAC, ransacReprojThreshold=3.0)` | RANSAC, ngưỡng reproject **3.0 px** | ma trận affine 2×3 `M`, mặt nạ inlier |
| 7. Phân rã ma trận | Lượng giác từ `M = [[a,b,tx],[c,d,ty]]` | `math.sqrt`, `math.atan2`, `math.degrees`, `math.hypot` | — | **translation, rotation, scale** |

Công thức phân rã ở bước 7 ([code](stable_frame_extractor.py#L128-L130)):

```python
scale       = math.sqrt(a*a + c*c)        # tỉ lệ zoom  → tiêu chí Scale
rotation    = math.degrees(math.atan2(c, a))  # góc xoay (độ) → tiêu chí Rotation
translation = math.hypot(tx, ty)          # độ dịch (pixel) → tiêu chí Translation
```

> Trường hợp lỗi (ít hơn 6 match, ước lượng thất bại) → gán giá trị phạt cực đại (`translation=1e6, rotation=180, scale=2`) để frame đó bị loại tự nhiên khi chấm điểm.

### 3bis.2. Chuỗi phương pháp để **chấm điểm** (3 con số + độ nét → 1 điểm)

| Bước | Phương pháp | Hàm thư viện cụ thể | Ghi chú |
|---|---|---|---|
| 1. Đo độ nét | **Phương sai của Laplacian** (no-reference blur metric) | `cv2.Laplacian(gray, cv2.CV_64F).var()` | càng cao càng nét |
| 2. Chuẩn bị 4 mảng | translation, `abs(rotation)`, `abs(scale−1)`, sharpness | `numpy.array(...)` | gộp toàn bộ frame |
| 3. Chuẩn hoá | **Min-max normalization** về [0,1] | `(v − v.min()) / (v.max() − v.min())` bằng NumPy | trả 0.5 nếu mọi giá trị bằng nhau |
| 4. Tính điểm rung | Tổng có trọng số | phép cộng NumPy | `motion = 1.0·transₙ + 1.0·rotₙ + 0.5·scaleₙ` |
| 5. Tính điểm ổn định | Nét trừ rung | phép trừ NumPy | `stability = 1.0·sharpₙ − motion` |
| 6. Ngưỡng độ nét (chế độ lọc cứng) | So với **trung vị** | `numpy.median(...)` × hệ số | ngưỡng thích nghi theo video |

Các hàm liên quan trong mã nguồn: [`sharpness_laplacian`](stable_frame_extractor.py#L138), [`_normalize`](stable_frame_extractor.py#L146), [`compute_scores`](stable_frame_extractor.py#L154).

### 3bis.3. Vì sao chọn các phương pháp/thư viện này

- **OpenCV cho toàn bộ thị giác máy tính:** là thư viện CV chuẩn công nghiệp, các hàm `estimateAffinePartial2D`, `ORB`, `BFMatcher`, `Laplacian` đều được tối ưu C++ → đủ nhanh cho video hàng chục nghìn frame mà không cần GPU.
- **Brute-force matcher thay vì FLANN:** với ≤1000 đặc trưng/frame, brute-force cho kết quả *chính xác* (không xấp xỉ) và vẫn nhanh; tránh chi phí dựng chỉ mục của FLANN.
- **RANSAC là lõi chống nhiễu:** thuật toán đồng thuận mẫu ngẫu nhiên — cách tiêu chuẩn để ước lượng mô hình hình học khi có outlier (vật thể động, match sai).
- **Phương sai Laplacian:** phương pháp đo blur *không cần ảnh tham chiếu* phổ biến nhất (Pech-Pacheco et al.), chỉ một dòng OpenCV, rất rẻ.
- **NumPy cho chuẩn hoá & thống kê:** vector hoá toàn bộ phép chuẩn hoá/median trên hàng nghìn frame trong vài mili-giây.

---

## 4. Tiêu chí thứ tư: Độ nét (chống nhoè) — vì sao chuyển động thấp *chưa đủ*

Ba tiêu chí trên chỉ đo **rung do camera dịch chuyển**. Nhưng một frame có thể **camera đứng yên mà vẫn nhoè** vì:
- Mất nét (defocus) do lấy nét sai.
- Điều kiện thiếu sáng, phơi sáng dài.
- Vật thể chính chuyển động dù nền tĩnh.

Vì vậy cần một chỉ báo độ nét **độc lập với chuyển động giữa các frame**:

### Phương sai của Laplacian (`sharpness_laplacian`)

```python
sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
```

- **Nguyên lý:** Laplacian là đạo hàm bậc hai → phản ứng mạnh ở **cạnh sắc nét**. Ảnh nét có nhiều cạnh rõ ⇒ giá trị Laplacian phân tán rộng ⇒ **phương sai cao**. Ảnh nhoè làm cạnh nhoà ⇒ Laplacian gần 0 khắp nơi ⇒ **phương sai thấp**.
- **Vì sao chọn phương pháp này:** rẻ, không cần tham chiếu (no-reference), là chuẩn công nghiệp để đo blur. Không cần biết ảnh "đúng" trông ra sao — chỉ đọc chính bản thân ảnh.
- **Điểm hạn chế đã xử lý:** giá trị tuyệt đối của phương sai phụ thuộc nội dung cảnh (cảnh nhiều texture luôn cao hơn cảnh trơn). Nên chương trình **không dùng ngưỡng tuyệt đối** mà so với **median của cả video** (xem mục 6).

---

## 5. Cách tổng hợp thành một điểm số — vì sao chuẩn hoá rồi mới cộng

Bốn đại lượng có **đơn vị và thang đo hoàn toàn khác nhau**: translation (pixel, có thể 0–100+), rotation (độ, 0–180), scale-lệch (0–1), sharpness (0–vài nghìn). Cộng thẳng thì đại lượng có thang lớn sẽ **át** các đại lượng khác.

Giải pháp ([code](stable_frame_extractor.py#L154-L190)): **chuẩn hoá min-max về [0, 1]** trên toàn bộ frame của video, rồi cộng có trọng số:

```python
motion_score    = 1.0·trans_norm + 1.0·rot_norm + 0.5·scale_norm
stability_score = 1.0·sharpness_norm − motion_score
```

**Diễn giải trọng số:**
- Translation và rotation: trọng số **1.0** (quan trọng ngang nhau, cùng gây blur mạnh).
- Scale: **0.5** (ảnh hưởng nhẹ hơn, mục 3.3).
- Sharpness: **1.0**, mang **dấu cộng** — nét càng cao điểm càng cao; trong khi chuyển động mang **dấu trừ** — rung càng nhiều điểm càng thấp.

⇒ `stability_score` cao = **vừa đứng yên vừa nét**. Đây chính là frame ta muốn.

**Vì sao chuẩn hoá theo từng video (tương đối) thay vì ngưỡng cố định (tuyệt đối)?**
Mức rung "bình thường" của một robot đi bộ khác hẳn robot chạy. Chuẩn hoá theo phân bố của chính video giúp thuật toán **tự thích nghi**: luôn tìm được các frame *ổn định nhất tương đối* trong ngữ cảnh video đó, thay vì phụ thuộc một hằng số chỉnh tay không phổ quát.

---

## 6. Hai chế độ chọn frame — vì sao có cả hai

### 6.1. Chế độ xếp hạng (mặc định)
Xếp toàn bộ frame theo `stability_score` giảm dần, lấy top-N (`--top`). **Luôn trả về kết quả**, kể cả video rung mạnh — hữu ích khi không có frame nào "đứng yên tuyệt đối" nhưng vẫn cần frame *tốt nhất có thể*.

### 6.2. Chế độ ngưỡng cứng (`--use-threshold`)
Lọc trước theo điều kiện tuyệt đối rồi mới xếp hạng ([code](stable_frame_extractor.py#L268-L295)):

```
translation ≤ max_translation (mặc định 3 px)
|rotation|  ≤ max_rotation    (mặc định 1°)
|scale − 1| ≤ scale_tol       (mặc định 0.03)
sharpness   ≥ median × 0.5     (loại frame nhoè hơn nửa mức trung vị)
```

Dùng khi bạn cần **đảm bảo chất lượng tối thiểu**, ví dụ cho reconstruction cần frame gần như tĩnh tuyệt đối. Nếu không frame nào đạt, chương trình **tự động lùi về chế độ xếp hạng** để không trả về rỗng.

> Ngưỡng độ nét dùng **median × hệ số** thay vì hằng số, vì lý do đã nêu ở mục 4: giá trị Laplacian tuyệt đối phụ thuộc cảnh.

### 6.3. Giãn cách tối thiểu (`--min-gap`)
Nhiều frame ổn định thường **nằm sát nhau** (cùng một khoảnh khắc robot đứng yên) → gần như trùng lặp. `--min-gap N` buộc hai frame được chọn cách nhau ≥ N frame, cho bộ kết quả **đa dạng về nội dung**, tránh lãng phí hạn ngạch top-N vào các ảnh giống hệt.

---

## 7. Các quyết định kỹ thuật phụ trợ

| Quyết định | Lý do |
|---|---|
| Resize xuống 960px để đo feature, nhưng **lưu ảnh gốc** | Feature matching trên ảnh nhỏ nhanh hơn nhiều mà độ chính xác chuyển động gần như không đổi; kết quả xuất ra vẫn full-resolution. |
| Frame đầu tiên gán translation=0, rotation=0, scale=1 | Không có frame trước để tham chiếu → coi như mốc trung tính. |
| Match thất bại (< 6 điểm) → **phạt nặng** (translation=1e6...) | Không đủ đặc trưng để khớp thường xảy ra khi ảnh quá mờ/tối/rung mạnh → chính xác là frame cần loại, nên gán điểm rung cực đại. |
| Xuất kèm `metrics_report.csv` | Cho phép kiểm chứng, vẽ biểu đồ, và tự tinh chỉnh ngưỡng theo dữ liệu thật thay vì đoán. |
| `--every N` bỏ bớt frame | Với video dài, xét mỗi N frame giảm thời gian xử lý mà vẫn phủ đều thời lượng. |

---

## 8. Tóm tắt: chuỗi lập luận chọn tiêu chí

1. **Đo chuyển động camera từ nội dung ảnh** (feature matching) — vì đó là cách duy nhất suy ra rung mà tách được khỏi vật thể động và nhiễu.
2. **Similarity transform (4 DOF)** thay vì homography đầy đủ — vì nó khớp *chính xác* 3 đại lượng cần đo, ổn định số học hơn, và phù hợp giả định chuyển động nhỏ giữa 2 frame liên tiếp.
3. **Translation / Rotation / Scale** — ba dạng chuyển động camera cơ bản, mỗi dạng gây blur theo cách riêng nên phải đo tách biệt; translation & rotation nặng ký hơn scale.
4. **Độ nét Laplacian** bổ sung — vì "đứng yên" chưa đảm bảo "sắc nét" (còn defocus, thiếu sáng).
5. **Chuẩn hoá tương đối + cộng có trọng số** — để gộp các đơn vị khác nhau công bằng và tự thích nghi theo mức rung của từng video.
6. **Hai chế độ + min-gap** — cân bằng giữa "luôn có kết quả" và "đảm bảo chất lượng tuyệt đối", đồng thời tránh trùng lặp.

---

## 9. Benchmark tốc độ xử lý thực tế & ước lượng thời gian cho video 10 phút

Đã đo trực tiếp trên máy chạy chương trình, dùng 2 video mp4 có sẵn trong thư mục dự án. **Không lưu ảnh kết quả** — chỉ đo thời gian của "pass đo" (decode frame + resize + grayscale + ORB detect/match + `estimateAffinePartial2D` + Laplacian), tức đúng phần tính toán nặng nhất của chương trình.

### 9.1. Video dùng để đo

| Video | Độ phân giải | FPS | Tổng frame | Thời lượng |
|---|---|---|---|---|
| `running_pov.mp4` | 360×640 | 25.00 | 552 | ~0.37 phút |
| `Full_B2_Patrol.mp4` | 1920×1080 (resize còn 960 khi đo) | 24.00 | 13.584 | ~9.43 phút |

`Full_B2_Patrol.mp4` gần với thực tế mục tiêu (video patrol POV robot dài ~10 phút) hơn nên được dùng làm cơ sở ước lượng chính.

### 9.2. Kết quả đo được — và một phát hiện quan trọng: **độ trễ dao động rất lớn**

| Lần đo | Điều kiện | Tốc độ | ms/frame |
|---|---|---|---|
| `running_pov.mp4`, chạy riêng 1 tiến trình, đo hết 552 frame | Tiến trình mới, chưa "warm" | 11.1 frame/s | 89.9 ms |
| `Full_B2_Patrol.mp4`, chạy riêng 1 tiến trình, mẫu 1200 frame | Tiến trình mới, đọc lần đầu file 2.6 GB | 4.8 frame/s | 207.4 ms |
| `Full_B2_Patrol.mp4`, chạy sau khi đã xử lý video khác trong cùng tiến trình, mẫu 800 frame | "Warm" (OpenCV/JIT đã khởi động, có thể cả cache đĩa) | 34.1 frame/s | 29.4 ms |

**Chênh lệch giữa lần đo nhanh nhất và chậm nhất lên tới ~7 lần** (29 ms so với 207 ms mỗi frame) dù cùng một video, cùng một đoạn frame gần đó. Nguyên nhân nhiều khả năng đến từ:

- **Cold start của OpenCV/Python:** lần gọi `ORB_create`/`BFMatcher` đầu tiên trong một tiến trình luôn chậm hơn các lần sau.
- **Cache đĩa (disk cache):** đọc lần đầu một file 2.6 GB từ đĩa (đặc biệt nếu là HDD, hoặc bị phần mềm diệt virus quét khi truy cập lần đầu) chậm hơn nhiều so với đọc lại khi hệ điều hành đã cache.
- **Nội dung cảnh thay đổi theo thời gian:** đoạn video có nhiều chi tiết/texture sẽ tạo ra nhiều đặc trưng hơn → ORB + BFMatcher tốn nhiều thời gian hơn đoạn cảnh trơn.
- **Tải nền của hệ điều hành** tại thời điểm đo (tiến trình khác, thermal throttling…).

→ Đây là lý do con số "thời gian xử lý" **không thể là một số cố định tuyệt đối** — nó phụ thuộc máy chạy, loại ổ đĩa, và nội dung video. Số liệu dưới đây được trình bày dưới dạng **khoảng (range)** để phản ánh đúng thực tế, thay vì đưa ra một con số giả-chính-xác.

### 9.3. Ước lượng cho video 10 phút (tương tự `Full_B2_Patrol.mp4`, 24 fps ⇒ ~14.400 frame)

| Kịch bản | ms/frame | Thời gian ước lượng (chỉ pass đo) |
|---|---|---|
| Tốt nhất quan sát được (warm, cache đĩa đã có) | 29.4 ms | ~423 s ≈ **7.0 phút** |
| Xấu nhất quan sát được (đọc nguội file lớn lần đầu) | 207.4 ms | ~2.986 s ≈ **49.8 phút** |
| **Điển hình, khuyến nghị dùng để lập kế hoạch** | ~60–90 ms | **~14–22 phút** |

**Lưu ý quan trọng — còn một pass thứ hai:** sau khi chọn xong frame, chương trình đọc lại video một lượt nữa (tuần tự, đến frame được chọn cuối cùng) để lấy đúng ảnh full-resolution ra lưu ([`save_frames`](stable_frame_extractor.py#L357)). Pass này **chỉ decode + ghi JPEG, không chạy ORB/matching** nên rẻ hơn nhiều so với pass đo, nhưng vẫn cộng thêm thời gian (ước lượng thô: +20–30% thời gian pass đo, do decode chiếm một phần đáng kể trong ms/frame ở trên). Với `--interval` mặc định (frame được chọn trải đều hết video), tổng thời gian chạy thực tế nên cộng thêm khoảng này.

**⇒ Ước lượng tổng thời gian chạy cho video 10 phút: khoảng 15–30 phút trong điều kiện bình thường, có thể nhanh hơn (~8 phút) nếu máy đã "warm" và đĩa nhanh, hoặc chậm hơn nhiều (~50–60 phút) nếu đọc nguội một file rất lớn trên ổ đĩa chậm.**

### 9.4. Cách rút ngắn thời gian xử lý

| Biện pháp | Hiệu quả |
|---|---|
| `--every 2` (hoặc cao hơn) | Giảm ~50% số frame chạy ORB+matching (phần tính toán nặng nhất). **Lưu ý:** không giảm thời gian decode vì `cap.read()` vẫn đọc mọi frame tuần tự, chỉ bỏ qua xử lý. |
| Giảm `--max-features` (ví dụ 500) | Ít đặc trưng hơn → matching nhanh hơn, đánh đổi độ chính xác ước lượng chuyển động khi cảnh phức tạp. |
| Đặt video trên SSD thay vì HDD | Giảm mạnh chi phí đọc nguội (yếu tố gây chênh lệch 7× ở trên). |
| Chạy thử một lần "khởi động" trước (đọc qua video một lượt) | Tận dụng cache đĩa của hệ điều hành cho lần chạy chính thức. |
| Dùng `orb` thay vì `sift` (đã là mặc định) | ORB nhanh hơn SIFT 5–10×. |

### 9.5. Khuyến nghị

Con số trên chỉ mang tính tham khảo lập kế hoạch. **Nên đo trực tiếp trên máy sẽ chạy production** bằng cách xử lý thử một đoạn video ngắn (1–2 phút) rồi ngoại suy theo số frame, vì tốc độ đĩa và cấu hình CPU ảnh hưởng lớn hơn bản thân thuật toán.

---

*Chương trình đã được kiểm thử end-to-end trên video tổng hợp có cửa sổ ổn định đã biết trước — thuật toán khoanh trúng đúng đoạn frame đứng yên (translation=0, rotation=0, scale=1.0, độ nét cao) và loại toàn bộ frame rung/nhoè.*
