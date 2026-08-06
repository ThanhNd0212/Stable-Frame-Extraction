"""
Stable Frame Extractor
=======================
Trích xuất những frame ổn định nhất (ít rung, ít nhòe) từ POV video của
humanoid robot bằng cách Ước lượng Camera Motion qua Feature Matching + Homography.

Luồng xử lý:
    Camera rung
        v
    Feature điểm ảnh (ORB / SIFT)
        v
    Tìm affine transform giữa 2 frame liên tiếp (estimateAffinePartial2D + RANSAC)
        v
    Phân rã ra Translation / Rotation / Scale
        v
    Nếu Translation ~ 0, Rotation ~ 0, Scale ~ 1  ->  frame ổn định
        (+ kiểm tra độ nét bằng phương sai Laplacian để loại frame bị nhoè)

Chương trình có 2 CHẾ ĐỘ tách biệt, chọn bằng --mode (mặc định "interval"):

    --mode interval (KHÔNG lọc theo ngưỡng cứng):
        Chia video thành các đoạn dài --interval giây; trong mỗi đoạn, danh
        sách frame lại được chia đều thành --per-interval nhóm con bằng nhau
        theo SỐ LƯỢNG frame (không phải theo mốc thời gian tuyệt đối), mỗi
        nhóm con lấy 1 frame ỔN ĐỊNH NHẤT (điểm stability_score cao nhất
        trong nhóm con đó) - đảm bảo các frame lấy ra trải đều dọc đoạn (bám
        overall motion của cả đoạn) thay vì dồn cụm, và luôn đủ K frame kể cả
        khi mật độ frame không đều. Ngoài ra lấy thêm 1 frame KÉM ỔN ĐỊNH
        NHẤT của cả đoạn (điểm thấp nhất) để đối chứng trực quan.
        Xuất vào <out>/interval_mode/.

    --mode threshold (CÓ lọc theo ngưỡng cứng translation/rotation/scale/sharpness):
        Không lấy mẫu theo đoạn thời gian - xuất TẤT CẢ frame đã đo, mỗi frame gắn
        nhãn đúng theo kết quả lọc: đạt cả 4 tiêu chí -> "stable_", không đạt ->
        "unstable_". Xuất vào <out>/threshold_mode/.

Thư mục output mặc định (--out) = "<tên video không đuôi>_ket_qua", vd input.mp4 -> input_ket_qua/.

Cách dùng:
    # Mặc định: chế độ interval, mỗi 3s lấy 1 frame ổn định nhất + 1 frame kém nhất
    python stable_frame_extractor_score.py input.mp4
    # Mỗi 5 giây chia 3 nhóm con đều nhau (theo số lượng frame), mỗi nhóm lấy 1
    # frame ổn định nhất (cách nhau tối thiểu 10 frame nếu min-gap cho phép)
    python stable_frame_extractor_score.py input.mp4 --interval 5 --per-interval 3 --min-gap 10
    # Mỗi giây chia đều 5 nhóm frame liên tiếp, mỗi nhóm lấy 1 frame -> 5 frame/giây trải đều
    python stable_frame_extractor_score.py input.mp4 --interval 1 --per-interval 5
    # Tắt chế độ theo giây, quay lại top-N toàn video (vẫn thuộc --mode interval)
    python stable_frame_extractor_score.py input.mp4 --interval 0 --top 30
    # Chế độ threshold: xuất TOÀN BỘ frame, phân loại stable/unstable theo ngưỡng
    python stable_frame_extractor_score.py input.mp4 --mode threshold
    # Tắt overlay trên ảnh xuất ra
    python stable_frame_extractor_score.py input.mp4 --no-overlay
    # Xuất thêm video debug: mọi frame overlay điểm số xanh/đỏ theo thời gian thực
    python stable_frame_extractor_score.py input.mp4 --debug-video
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from dataclasses import dataclass, field

import cv2
import numpy as np

# Ép stdout/stderr sang UTF-8 để in được tiếng Việt trên console Windows.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8")
        except Exception:
            pass


# ----------------------------------------------------------------------------
# Cấu trúc dữ liệu cho mỗi frame
# ----------------------------------------------------------------------------
@dataclass
class FrameMetrics:
    index: int              # số thứ tự frame trong video
    timestamp: float        # thời điểm (giây)
    translation: float      # độ dịch chuyển (pixel) so với frame trước
    rotation: float         # độ xoay (độ) so với frame trước
    scale: float            # tỉ lệ zoom so với frame trước (1.0 = không đổi)
    sharpness: float        # độ nét (phương sai Laplacian) - càng cao càng nét
    inliers: int            # số điểm khớp inlier của phép ước lượng
    n_good: int = 0          # số ứng viên khớp TRƯỚC RANSAC (sau Lowe's ratio test)
                             # -> tách bạch "ít ứng viên do texture/ánh sáng" (Tầng 1)
                             #    khỏi "nhiều outlier do vật thể động" (Tầng 2 = RANSAC)
    sharp_thresh: float = 0.0    # ngưỡng sharpness ÁP RIÊNG cho frame này - mặc định do
                                  # compute_rolling_sharp_thresh() gán (rolling median cục bộ
                                  # theo thời gian, KHÔNG phải median toàn video) - tự thích
                                  # nghi theo texture/ánh sáng khu vực camera đang ở, tránh
                                  # báo nhoè nhầm khi camera đi qua vùng ít chi tiết.
    motion_score: float = 0.0    # điểm rung (0 = đứng yên tuyệt đối)
    stability_score: float = 0.0  # điểm tổng hợp (cao = ổn định + nét)
    frame: np.ndarray | None = field(default=None, repr=False)


# ----------------------------------------------------------------------------
# Ước lượng chuyển động camera giữa 2 frame
# ----------------------------------------------------------------------------
class CameraMotionEstimator:
    """Feature Matching + Affine/Homography để đo translation, rotation, scale."""

    def __init__(self, detector: str = "orb", max_features: int = 1000):
        self.detector_name = detector.lower()
        if self.detector_name == "sift":
            self.detector = cv2.SIFT_create(nfeatures=max_features)
            self.norm = cv2.NORM_L2
        else:  # ORB: nhanh, mặc định - phù hợp xử lý số lượng lớn frame
            self.detector = cv2.ORB_create(nfeatures=max_features)
            self.norm = cv2.NORM_HAMMING
        self.matcher = cv2.BFMatcher(self.norm)

    def _features(self, gray: np.ndarray):
        kp, des = self.detector.detectAndCompute(gray, None)
        return kp, des  

    def estimate(self, prev_gray: np.ndarray, curr_gray: np.ndarray):
        """
        Trả về (translation_px, rotation_deg, scale, n_inliers, n_good).
        n_good = số ứng viên khớp SAU Lowe's ratio test nhưng TRƯỚC RANSAC - cho biết
        có bao nhiêu điểm khớp khả dụng trước khi RANSAC lọc outlier, để tách được
        "ít điểm do texture/ánh sáng kém" khỏi "nhiều outlier do vật thể động".
        Nếu không ước lượng được -> translation/rotation lớn (coi như rung mạnh).
        """
        kp1, des1 = self._features(prev_gray)
        kp2, des2 = self._features(curr_gray)
        if des1 is None or des2 is None or len(kp1) < 6 or len(kp2) < 6:
            return None

        # KNN match + Lowe's ratio test để lọc match tốt
        matches = self.matcher.knnMatch(des1, des2, k=2)
        good = []
        for m_n in matches:
            if len(m_n) < 2:
                continue
            m, n = m_n
            if m.distance < 0.75 * n.distance:
                good.append(m)

        if len(good) < 6:
            return None

        pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good])

        # Affine từng phần: cho phép translation + rotation + scale đồng nhất
        M, inliers = cv2.estimateAffinePartial2D(
            pts1, pts2, method=cv2.RANSAC, ransacReprojThreshold=3.0
        )
        if M is None:
            return None

        n_inliers = int(inliers.sum()) if inliers is not None else 0

        # Phân rã ma trận affine 2x3:
        #   [ s*cos(t)  -s*sin(t)  tx ]
        #   [ s*sin(t)   s*cos(t)  ty ]
        a, b = M[0, 0], M[0, 1]
        c, d = M[1, 0], M[1, 1]
        tx, ty = M[0, 2], M[1, 2]

        scale = math.sqrt(max(a * a + c * c, 1e-12))
        rotation = math.degrees(math.atan2(c, a))
        translation = math.hypot(tx, ty)

        return translation, rotation, scale, n_inliers, len(good)


# ----------------------------------------------------------------------------
# Đo độ nét (chống nhoè)
# ----------------------------------------------------------------------------
def sharpness_laplacian(gray: np.ndarray) -> float:
    """Phương sai của Laplacian: ảnh nét -> nhiều cạnh -> phương sai cao."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# ----------------------------------------------------------------------------
# Chuẩn hoá và tính điểm tổng hợp
# ----------------------------------------------------------------------------
def _normalize(values: np.ndarray) -> np.ndarray:
    """Đưa về [0, 1]. Trả 0.5 nếu tất cả bằng nhau."""
    vmin, vmax = values.min(), values.max()
    if vmax - vmin < 1e-9:
        return np.full_like(values, 0.5, dtype=np.float64)
    return (values - vmin) / (vmax - vmin)


def compute_scores(
    metrics: list[FrameMetrics],
    w_translation: float = 1.0,
    w_rotation: float = 1.0,
    w_scale: float = 0.5,
    w_sharpness: float = 1.0,
) -> None:
    """
    Gán motion_score và stability_score cho từng frame (in-place).

    - motion_score: rung càng nhiều điểm càng cao (thấp = ổn định).
    - stability_score: cao = vừa ổn định vừa nét.
    """
    if not metrics:
        return

    trans = np.array([m.translation for m in metrics], dtype=np.float64)
    rot = np.array([abs(m.rotation) for m in metrics], dtype=np.float64)
    scl = np.array([abs(m.scale - 1.0) for m in metrics], dtype=np.float64)
    shp = np.array([m.sharpness for m in metrics], dtype=np.float64)

    trans_n = _normalize(trans)
    rot_n = _normalize(rot)
    scl_n = _normalize(scl)
    shp_n = _normalize(shp)

    for i, m in enumerate(metrics):
        motion = (
            w_translation * trans_n[i]
            + w_rotation * rot_n[i]
            + w_scale * scl_n[i]
        )
        m.motion_score = float(motion)
        # Ổn định = ít chuyển động + nét
        m.stability_score = float(
            w_sharpness * shp_n[i] - motion
        )


# ----------------------------------------------------------------------------
# Bộ trích xuất chính
# ----------------------------------------------------------------------------
def extract_stable_frames(
    video_path: str,
    detector: str = "orb",
    every: int = 1,
    max_features: int = 1000,
    resize_width: int | None = 960,
):
    """
    Duyệt video, đo chuyển động + độ nét cho từng frame.
    Trả về danh sách FrameMetrics (đã giữ ảnh gốc trong .frame).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở được video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    estimator = CameraMotionEstimator(detector=detector, max_features=max_features)

    metrics: list[FrameMetrics] = []
    prev_gray = None
    idx = -1

    print(f"[i] Video: {video_path}")
    print(f"[i] FPS={fps:.2f}  Tổng frame={total}  detector={detector}  every={every}")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if every > 1 and idx % every != 0:
            continue

        # Thu nhỏ để tăng tốc feature matching (giữ ảnh gốc để xuất ra)
        proc = frame
        if resize_width and frame.shape[1] > resize_width:
            scale_r = resize_width / frame.shape[1]
            proc = cv2.resize(frame, None, fx=scale_r, fy=scale_r,
                              interpolation=cv2.INTER_AREA)

        gray = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY)
        sharp = sharpness_laplacian(gray)
        timestamp = idx / fps

        # LƯU Ý: không giữ ảnh trong RAM (frame=None) để tránh hết bộ nhớ với
        # video dài; frame cần lưu sẽ được đọc lại từ video theo index sau này.
        if prev_gray is None:
            # Frame đầu: không có chuyển động tham chiếu -> coi như đứng yên
            metrics.append(FrameMetrics(
                index=idx, timestamp=timestamp,
                translation=0.0, rotation=0.0, scale=1.0,
                sharpness=sharp, inliers=0, frame=None,
            ))
        else:
            est = estimator.estimate(prev_gray, gray)
            if est is None:
                # Không ước lượng được -> phạt nặng (coi là rung mạnh)
                metrics.append(FrameMetrics(
                    index=idx, timestamp=timestamp,
                    translation=1e6, rotation=180.0, scale=2.0,
                    sharpness=sharp, inliers=0, frame=None,
                ))
            else:
                translation, rotation, scale, inl, n_good = est
                metrics.append(FrameMetrics(
                    index=idx, timestamp=timestamp,
                    translation=translation, rotation=rotation, scale=scale,
                    sharpness=sharp, inliers=inl, n_good=n_good, frame=None,
                ))

        prev_gray = gray
        if idx % 100 == 0:
            print(f"    ...đã xử lý frame {idx}", end="\r")

    cap.release()
    print(f"\n[i] Đã đo {len(metrics)} frame.")
    return metrics, fps


# ----------------------------------------------------------------------------
# Phân loại ổn định (dùng chung cho lọc pool VÀ tô màu overlay)
# ----------------------------------------------------------------------------
STABLE_COLOR = (100, 200, 80)     # BGR - xanh lá (khớp màu inlier đã dùng ở RANSAC)
UNSTABLE_COLOR = (60, 60, 220)    # BGR - đỏ (khớp màu outlier đã dùng ở RANSAC)
NEUTRAL_COLOR = (210, 210, 210)   # BGR - xám nhạt (cho Motion/Stab, không có ngưỡng riêng)


def stability_checks(
    m: FrameMetrics,
    max_translation: float = 2.63,
    max_rotation: float = 0.27,
    scale_tol: float = 0.018,
) -> dict[str, bool]:
    """
    Kết quả pass/fail của TỪNG tiêu chí riêng lẻ (không gộp chung).
    Dùng để tô màu từng dòng chỉ số độc lập - 1 frame có thể đồng thời vừa
    translation đạt (xanh) vừa rotation không đạt (đỏ), thay vì cả khối chỉ
    có 1 màu duy nhất theo kết luận tổng.

    Ngưỡng sharpness đọc từ m.sharp_thresh (gán riêng từng frame bởi
    compute_rolling_sharp_thresh) thay vì nhận qua tham số - vì ngưỡng này
    khác nhau theo TỪNG frame (rolling theo thời gian), không phải 1 hằng số
    chung cho cả video.
    """
    return {
        "translation": m.translation <= max_translation,
        "rotation": abs(m.rotation) <= max_rotation,
        "scale": abs(m.scale - 1.0) <= scale_tol,
        "sharpness": m.sharpness >= m.sharp_thresh,
    }


def is_frame_stable(
    m: FrameMetrics,
    max_translation: float = 2.63,
    max_rotation: float = 0.27,
    scale_tol: float = 0.018,
) -> bool:
    """
    True nếu 1 frame đơn lẻ đạt ĐỒNG THỜI cả 4 ngưỡng cứng. Dùng cho
    filter_by_threshold (lọc cả danh sách) và cho nhãn tổng quan
    STABLE/UNSTABLE ở overlay (khác với màu của từng dòng chỉ số riêng lẻ).
    """
    checks = stability_checks(m, max_translation, max_rotation, scale_tol)
    return all(checks.values())


def sharpness_threshold(metrics: list[FrameMetrics], ratio: float = 0.5) -> float:
    """Ngưỡng độ nét tuyệt đối = median(sharpness toàn video) * ratio.

    LƯU Ý: đây là ngưỡng GLOBAL (1 số duy nhất cho cả video) - dễ báo nhoè
    NHẦM khi camera đi qua vùng ít texture (xem BAO_CAO/merge_data.ipynb
    Mục "rolling baseline"). Để phân loại STABLE/UNSTABLE thực tế, dùng
    compute_rolling_sharp_thresh() bên dưới thay vì hàm này. Hàm này vẫn giữ
    lại cho mục đích tham khảo/so sánh nhanh (ví dụ trong notebook phân tích).
    """
    if not metrics:
        return 0.0
    return float(np.median([m.sharpness for m in metrics])) * ratio


def compute_rolling_sharp_thresh(
    metrics: list[FrameMetrics], window_frames: int = 72, ratio: float = 0.5
) -> None:
    """
    Gán m.sharp_thresh cho TỪNG frame = median(sharpness) trong cửa sổ
    [index-W/2, index+W/2] * ratio - "baseline cục bộ" theo THỜI GIAN, thay
    vì 1 ngưỡng cố định cho cả video.

    Vì sao cần: sharpness (phương sai Laplacian) bị chi phối rất mạnh bởi
    TEXTURE của cảnh (tường trơn ít cạnh -> sharpness thấp dù ảnh hoàn toàn
    nét), không chỉ bởi nhoè thật. Ngưỡng global dễ báo nhoè NHẦM khi camera
    đi qua khu vực ít chi tiết. Rolling median tách được biến thiên CHẬM
    (texture/ánh sáng đổi theo khu vực - baseline tự trôi theo) khỏi biến
    thiên NHANH (nhoè thật - lệch đột ngột so với baseline cục bộ).

    window_frames dùng ĐÚNG chỉ số frame thật (m.index), không phải vị trí
    trong list - nên vẫn đúng nghĩa "W frame video" kể cả khi chạy với
    --every N > 1 (bỏ bớt frame khi đo).

    Cách chọn window_frames: phải LỚN hơn thời lượng 1 đợt rung/nhoè thật
    (để không bị chính đoạn nhoè kéo lệch baseline) nhưng NHỎ hơn thời gian
    camera lưu lại 1 khu vực texture (để bám kịp lúc cảnh đổi vùng). Mặc
    định 72 frame (~2.4s @30fps) ước lượng từ dữ liệu thật - xem
    merge_data.ipynb Mục "Xác định W".
    """
    if not metrics:
        return
    idx = np.array([m.index for m in metrics])
    sharp = np.array([m.sharpness for m in metrics], dtype=np.float64)
    half = max(1, window_frames // 2)
    lo_pos = np.searchsorted(idx, idx - half, side="left")
    hi_pos = np.searchsorted(idx, idx + half, side="right")
    for i, m in enumerate(metrics):
        window_vals = sharp[lo_pos[i]:hi_pos[i]]
        baseline = float(np.median(window_vals)) if len(window_vals) else m.sharpness
        m.sharp_thresh = baseline * ratio


def draw_metrics_overlay(
    frame: np.ndarray, m: FrameMetrics,
    max_translation: float = 2.63, max_rotation: float = 0.27, scale_tol: float = 0.018,
) -> np.ndarray:
    """
    Vẽ translation/rotation/scale/sharpness (raw) + motion_score/stability_score
    (đã chuẩn hoá) lên góc trên-trái của frame.

    MỖI DÒNG tự tô màu theo đúng ngưỡng của riêng nó: ĐỎ chỉ khi chính đại
    lượng đó vi phạm ngưỡng, XANH khi đạt - không phải cả khối cùng 1 màu
    theo kết luận tổng. Ví dụ 1 frame có thể translation xanh (đạt) nhưng
    rotation đỏ (vượt ngưỡng) trong cùng 1 overlay.

    Nhãn STABLE/UNSTABLE ở dòng đầu vẫn là kết luận TỔNG (cả 4 tiêu chí cùng
    đạt mới xanh) - dùng is_frame_stable(), tách biệt với màu từng dòng bên dưới.
    Motion/Stab là điểm ĐÃ CHUẨN HOÁ theo toàn video (tương đối, không có
    ngưỡng tuyệt đối riêng) nên luôn tô màu xám trung tính, không xanh/đỏ.

    Trả về ảnh mới (không sửa `frame` gốc truyền vào).
    """
    checks = stability_checks(m, max_translation, max_rotation, scale_tol)
    overall_stable = all(checks.values())
    label_color = STABLE_COLOR if overall_stable else UNSTABLE_COLOR
    label = "STABLE" if overall_stable else "UNSTABLE"

    def c(ok: bool) -> tuple:
        return STABLE_COLOR if ok else UNSTABLE_COLOR

    lines = [
        (label, label_color),
        (f"Trans : {m.translation:6.2f} px", c(checks["translation"])),
        (f"Rot   : {m.rotation:6.2f} deg", c(checks["rotation"])),
        (f"Scale : {m.scale:6.3f}", c(checks["scale"])),
        (f"Sharp : {m.sharpness:8.1f}", c(checks["sharpness"])),
        (f"Motion: {m.motion_score:6.3f}", NEUTRAL_COLOR),
        (f"Stab  : {m.stability_score:6.3f}", NEUTRAL_COLOR),
    ]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale_f = max(0.5, frame.shape[1] / 1600)
    thick = max(1, int(round(scale_f * 2)))
    line_h = int(28 * scale_f) + 6
    pad = int(10 * scale_f)
    box_w = int(300 * scale_f)
    box_h = line_h * len(lines) + pad * 2

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (box_w, box_h), (0, 0, 0), -1)
    out = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)

    y = pad + line_h - 8
    for i, (line, color) in enumerate(lines):
        weight = thick + 1 if i == 0 else thick
        cv2.putText(out, line, (pad, y), font, scale_f * 0.75, color, weight, cv2.LINE_AA)
        y += line_h
    return out


# ----------------------------------------------------------------------------
# Lọc frame ổn định theo ngưỡng "cứng"
# ----------------------------------------------------------------------------
def filter_by_threshold(
    metrics: list[FrameMetrics],
    max_translation: float = 2.63,
    max_rotation: float = 0.27,
    scale_tol: float = 0.018,
) -> list[FrameMetrics]:
    """
    Giữ frame thoả: translation ~ 0, rotation ~ 0, scale ~ 1, và đủ nét.
    Ngưỡng độ nét đọc từ m.sharp_thresh (per-frame, rolling) - gọi
    compute_rolling_sharp_thresh(metrics, ...) trước khi dùng hàm này.
    """
    if not metrics:
        return []
    return [
        m for m in metrics
        if is_frame_stable(m, max_translation, max_rotation, scale_tol)
    ]


# ----------------------------------------------------------------------------
# Xuất kết quả
# ----------------------------------------------------------------------------
def _bucket_by_interval(
    metrics: list[FrameMetrics], interval_s: float
) -> dict[int, list[FrameMetrics]]:
    """Gom frame vào các "rổ" theo mốc thời gian: bucket = floor(timestamp / interval)."""
    buckets: dict[int, list[FrameMetrics]] = {}
    for m in metrics:
        b = int(m.timestamp // interval_s)
        buckets.setdefault(b, []).append(m)
    return buckets


def select_per_interval(
    metrics: list[FrameMetrics],
    interval_s: float,
    n_per_interval: int = 1,
    min_gap: int = 0,
    require_sharp: bool = False,
) -> list[FrameMetrics]:
    """
    Chia video thành các đoạn dài `interval_s` giây; trong mỗi đoạn, danh sách
    frame (đã sắp theo thời gian) lại được chia đều thành `n_per_interval` nhóm
    con bằng nhau theo SỐ LƯỢNG frame, và mỗi nhóm con chọn ĐÚNG 1 frame ổn
    định nhất (theo stability_score).

    Ví dụ --interval 1 --per-interval 5, đoạn có 25 frame: chia thành 5 nhóm
    5-frame liên tiếp theo thứ tự thời gian, mỗi nhóm lấy 1 frame điểm cao
    nhất -> vẫn ra 5 frame/giây trải đều dọc đoạn (bám overall motion của cả
    đoạn), thay vì có thể lấy 5 frame dồn cụm ở một chỗ nếu chỉ xếp hạng
    top-K trên cả đoạn. Chia theo SỐ LƯỢNG (thay vì theo mốc thời gian tuyệt
    đối) để luôn đủ K frame/đoạn kể cả khi mật độ frame không đều (--every
    lớn, frame rate thực tế dao động).

    n_per_interval: số nhóm con (= số frame tối đa lấy) trong mỗi đoạn (K).
             K=1 -> lấy 1 frame/đoạn (tương đương hành vi cũ).
    min_gap: khoảng cách frame tối thiểu giữa các frame chọn TRONG cùng một đoạn,
             để K frame không nằm sát nhau (gần như trùng). 0 = không ràng buộc.
    require_sharp: nếu True, bỏ qua frame có sharpness < m.sharp_thresh (ngưỡng
             rolling per-frame - cần gọi compute_rolling_sharp_thresh() trước) khi
             chọn; nếu cả nhóm con đều bị loại thì vẫn lấy theo điểm để không
             bỏ trống nhóm.
    """
    if not metrics or interval_s <= 0:
        return []
    k = max(1, int(n_per_interval))

    buckets = _bucket_by_interval(metrics, interval_s)

    selected: list[FrameMetrics] = []
    for b in sorted(buckets):
        group = sorted(buckets[b], key=lambda m: m.timestamp)  # thứ tự thời gian trong đoạn
        n = len(group)
        chosen: list[FrameMetrics] = []
        for j in range(k):
            lo = (j * n) // k
            hi = ((j + 1) * n) // k
            sub_group = group[lo:hi]
            if not sub_group:
                continue  # đoạn có ít frame hơn K -> nhóm con này trống, bỏ qua
            sharp_enough = [m for m in sub_group if m.sharpness >= m.sharp_thresh] if require_sharp else sub_group
            pool = sharp_enough if sharp_enough else sub_group  # tránh bỏ trống nhóm con
            ranked = sorted(pool, key=lambda m: m.stability_score, reverse=True)
            for m in ranked:
                if min_gap > 0 and any(abs(m.index - c.index) < min_gap for c in chosen):
                    continue  # quá sát frame đã chọn trong đoạn -> thử frame kế tiếp trong nhóm con
                chosen.append(m)
                break
        selected.extend(chosen)
    return selected


def select_worst_per_interval(
    metrics: list[FrameMetrics], interval_s: float
) -> list[FrameMetrics]:
    """
    Lấy frame có stability_score THẤP NHẤT trong mỗi đoạn `interval_s` giây
    (đúng cùng cách chia đoạn với select_per_interval, nhưng lấy đáy thay vì đỉnh).

    Mục đích: đối chứng trực quan với frame ổn định nhất cùng đoạn, để kiểm tra
    thuật toán chấm điểm có hợp lý không (frame rung/nhoè phải rõ rệt kém hơn).
    """
    if not metrics or interval_s <= 0:
        return []
    buckets = _bucket_by_interval(metrics, interval_s)
    return [min(group, key=lambda m: m.stability_score) for group in buckets.values()]


def save_frames(
    groups: list[tuple[str, list[FrameMetrics]]], out_dir: str, video_path: str,
    overlay: bool = True,
    max_translation: float = 2.63, max_rotation: float = 0.27, scale_tol: float = 0.018,
) -> None:
    """
    Lưu các frame đã chọn ra ảnh full-resolution, đặt tên theo `prefix` của từng nhóm.

    groups: danh sách (prefix, danh_sách_frame), ví dụ
            [("stable", best_frames), ("unstable", worst_frames)]
            -> file xuất ra dạng "stable_000_f...jpg", "unstable_000_f...jpg".

    overlay: nếu True, chèn khối text translation/rotation/scale/motion/sharpness
             lên góc trên-trái mỗi ảnh, màu XANH nếu frame đạt ngưỡng ổn định
             (is_frame_stable), màu ĐỎ nếu không - độc lập với việc frame đó
             được xếp vào nhóm "stable"/"unstable" hay không (nhóm chỉ là thứ
             hạng tương đối trong đoạn, còn màu overlay là đánh giá tuyệt đối).

    Vì pass đo KHÔNG giữ ảnh trong RAM (tiết kiệm bộ nhớ), ta đọc lại video
    tuần tự đúng MỘT lượt (dùng chung cho mọi nhóm) và bắt các frame có index
    nằm trong danh sách chọn. Đọc tuần tự (không seek) đảm bảo lấy đúng frame
    với mọi codec.
    """
    os.makedirs(out_dir, exist_ok=True)
    # index -> danh sách (prefix, rank, metric): 1 frame có thể thuộc nhiều nhóm
    # (ví dụ đoạn chỉ có 1 frame -> vừa là frame tốt nhất vừa là frame tệ nhất)
    wanted: dict[int, list[tuple[str, int, FrameMetrics]]] = {}
    total = 0
    for prefix, lst in groups:
        for rank, m in enumerate(sorted(lst, key=lambda x: x.index)):
            wanted.setdefault(m.index, []).append((prefix, rank, m))
            total += 1
    if not wanted:
        print("[!] Không có frame nào để lưu.")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở lại được video để lưu frame: {video_path}")

    last_idx = max(wanted)
    saved = 0
    idx = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx in wanted:
            for prefix, rank, m in wanted[idx]:
                out_frame = frame
                if overlay:
                    out_frame = draw_metrics_overlay(
                        frame, m, max_translation, max_rotation, scale_tol
                    )
                # rank :06d (không phải :03d) vì threshold_mode có thể xuất hàng nghìn
                # frame/nhóm - cần đủ chữ số 0 đệm để tên file sắp xếp đúng thứ tự.
                name = f"{prefix}_{rank:06d}_f{m.index:06d}_t{m.timestamp:07.2f}s.jpg"
                cv2.imwrite(os.path.join(out_dir, name), out_frame,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                saved += 1
        if idx >= last_idx:
            break
    cap.release()
    print(f"[i] Đã lưu {saved}/{total} frame vào: {out_dir}")


def export_debug_video(
    metrics: list[FrameMetrics], video_path: str, out_path: str,
    max_translation: float = 2.63, max_rotation: float = 0.27, scale_tol: float = 0.018,
) -> None:
    """
    Xuất 1 video mới: mỗi frame đã đo được overlay translation/rotation/scale/
    motion/sharpness, màu XANH khi đạt ngưỡng ổn định, ĐỎ khi không - để tua
    xem điểm số biến đổi theo thời gian thực, phục vụ tinh chỉnh ngưỡng.

    Chỉ ghi những frame ĐÃ CÓ trong `metrics` (tức frame đã được đo ở
    extract_stable_frames). Nếu chạy với --every N > 1, video debug vì vậy
    chỉ chứa 1/N số frame gốc - phát nhanh/giật hơn video gốc nhưng xử lý
    nhanh hơn nhiều so với ghi đủ mọi frame.
    """
    by_index = {m.index: m for m in metrics}
    if not by_index:
        print("[!] Không có metrics để xuất video debug.")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở lại được video để xuất debug: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Không tạo được video writer cho: {out_path}")

    last_idx = max(by_index)
    idx = -1
    written = 0
    print(f"[i] Đang xuất video debug ({len(by_index)} frame dự kiến)...")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        m = by_index.get(idx)
        if m is not None:
            writer.write(draw_metrics_overlay(
                frame, m, max_translation, max_rotation, scale_tol
            ))
            written += 1
            if written % 200 == 0:
                print(f"    ...đã ghi {written} frame", end="\r")
        if idx >= last_idx:
            break
    cap.release()
    writer.release()
    print(f"\n[i] Đã xuất video debug: {out_path} ({written} frame)")


def save_report(metrics: list[FrameMetrics], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "metrics_report.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "index", "timestamp_s", "translation_px", "rotation_deg",
            "scale", "sharpness", "sharp_thresh", "inliers", "n_good",
            "motion_score", "stability_score",
        ])
        for m in metrics:
            writer.writerow([
                m.index, f"{m.timestamp:.3f}", f"{m.translation:.4f}",
                f"{m.rotation:.4f}", f"{m.scale:.5f}", f"{m.sharpness:.2f}",
                f"{m.sharp_thresh:.2f}", m.inliers, m.n_good,
                f"{m.motion_score:.4f}", f"{m.stability_score:.4f}",
            ])
    print(f"[i] Đã ghi báo cáo: {path}")


# ----------------------------------------------------------------------------
# Chế độ 1: interval (không lọc ngưỡng - 1 stable + 1 unstable mỗi đoạn)
# ----------------------------------------------------------------------------
def _print_frame_list(metrics: list[FrameMetrics], title: str) -> None:
    if not metrics:
        return
    print(f"\n=== {title} ===")
    for m in metrics[:min(10, len(metrics))]:
        print(f"  f{m.index:6d} t={m.timestamp:6.2f}s | "
              f"trans={m.translation:7.2f}px rot={m.rotation:6.2f}° "
              f"scale={m.scale:5.3f} sharp={m.sharpness:8.1f} "
              f"score={m.stability_score:6.3f}")


def run_interval_mode(metrics: list[FrameMetrics], args) -> None:
    """
    KHÔNG lọc theo ngưỡng cứng. Mỗi đoạn --interval giây, lấy --per-interval
    frame ỔN ĐỊNH NHẤT (điểm stability_score cao nhất) + 1 frame KÉM ỔN ĐỊNH
    NHẤT (điểm thấp nhất) trong CHÍNH đoạn đó để đối chứng trực quan.
    Xuất vào <out>/interval_mode/.
    """
    out_dir = os.path.join(args.out, "interval_mode")
    selected: list[FrameMetrics]
    worst: list[FrameMetrics] = []

    if args.interval > 0:
        selected = select_per_interval(
            metrics, args.interval,
            n_per_interval=args.per_interval, min_gap=args.min_gap,
        )
        if args.no_unstable:
            print(f"[i] [interval_mode] Mỗi {args.interval:g}s: {args.per_interval} frame ổn định "
                  f"nhất -> {len(selected)} stable (bỏ qua frame unstable theo --no-unstable).")
        else:
            worst = select_worst_per_interval(metrics, args.interval)
            print(f"[i] [interval_mode] Mỗi {args.interval:g}s: {args.per_interval} frame ổn định "
                  f"nhất + 1 frame kém ổn định nhất -> {len(selected)} stable, {len(worst)} unstable.")
    else:
        # Biến thể top-N toàn video (khi --interval 0) - vẫn thuộc chế độ interval,
        # không có khái niệm "mỗi đoạn" nên không có frame unstable đối chứng.
        ranked = sorted(metrics, key=lambda m: m.stability_score, reverse=True)
        if args.min_gap > 0:
            selected = []
            for m in ranked:
                if all(abs(m.index - s.index) >= args.min_gap for s in selected):
                    selected.append(m)
                if len(selected) >= args.top:
                    break
        else:
            selected = ranked[:args.top]
        print(f"[i] [interval_mode] Top-{args.top} toàn video -> {len(selected)} stable.")

    selected.sort(key=lambda m: m.index)
    worst.sort(key=lambda m: m.index)
    groups = [("stable", selected)]
    if worst:
        groups.append(("unstable", worst))
    save_frames(
        groups, out_dir, args.video,
        overlay=not args.no_overlay,
        max_translation=args.max_translation, max_rotation=args.max_rotation,
        scale_tol=args.scale_tol,
    )

    if args.debug_video:
        debug_out = args.debug_video_out or os.path.join(args.out, "debug_video.mp4")
        export_debug_video(
            metrics, args.video, debug_out,
            max_translation=args.max_translation, max_rotation=args.max_rotation,
            scale_tol=args.scale_tol,
        )

    _print_frame_list(selected, "Top frame ổn định")
    _print_frame_list(worst, "Frame kém ổn định nhất (đối chứng, mỗi đoạn)")


# ----------------------------------------------------------------------------
# Chế độ 2: threshold (lọc ngưỡng cứng - xuất TẤT CẢ frame, gắn nhãn stable/unstable)
# ----------------------------------------------------------------------------
def run_threshold_mode(metrics: list[FrameMetrics], args) -> None:
    """
    Lọc theo ngưỡng cứng translation/rotation/scale/sharpness (is_frame_stable).
    KHÔNG lấy mẫu theo đoạn thời gian - xuất TOÀN BỘ frame đã đo, mỗi frame gắn
    đúng nhãn theo kết quả lọc: đạt cả 4 tiêu chí -> "stable_", không đạt ->
    "unstable_" (khớp nhau giữa tên file và nhãn overlay, không như khi dùng
    chung 1 pool đã lọc để chọn "kém nhất trong số đã đạt" như trước đây).
    Xuất vào <out>/threshold_mode/.
    """
    out_dir = os.path.join(args.out, "threshold_mode")
    stable: list[FrameMetrics] = []
    unstable: list[FrameMetrics] = []
    for m in metrics:
        target = stable if is_frame_stable(
            m, args.max_translation, args.max_rotation, args.scale_tol
        ) else unstable
        target.append(m)

    pct = len(stable) / len(metrics) * 100
    groups = [("stable", stable)]
    if args.no_unstable:
        print(f"[i] [threshold_mode] {len(stable)}/{len(metrics)} frame đạt ngưỡng ({pct:.1f}%), "
              f"{len(unstable)} không đạt (bỏ qua, không xuất ảnh theo --no-unstable) "
              f"- xuất {len(stable)} frame vào {out_dir}.")
    else:
        groups.append(("unstable", unstable))
        print(f"[i] [threshold_mode] {len(stable)}/{len(metrics)} frame đạt ngưỡng ({pct:.1f}%), "
              f"{len(unstable)} không đạt - xuất TOÀN BỘ {len(metrics)} frame vào {out_dir}.")

    save_frames(
        groups, out_dir, args.video,
        overlay=not args.no_overlay,
        max_translation=args.max_translation, max_rotation=args.max_rotation,
        scale_tol=args.scale_tol,
    )

    if args.debug_video:
        debug_out = args.debug_video_out or os.path.join(args.out, "debug_video.mp4")
        export_debug_video(
            metrics, args.video, debug_out,
            max_translation=args.max_translation, max_rotation=args.max_rotation,
            scale_tol=args.scale_tol,
        )

    _print_frame_list(sorted(stable, key=lambda m: m.stability_score, reverse=True),
                       "Top frame ổn định (điểm cao nhất trong số đạt ngưỡng)")
    _print_frame_list(sorted(unstable, key=lambda m: m.stability_score),
                       "Frame kém ổn định nhất (điểm thấp nhất trong số không đạt ngưỡng)")


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Trích xuất frame ổn định nhất từ POV video (Feature Matching + Homography)."
    )
    ap.add_argument("video", help="Đường dẫn video đầu vào")
    ap.add_argument("--out", default=None,
                    help="Thư mục gốc xuất kết quả (mỗi chế độ tạo 1 thư mục con riêng). "
                         "Mặc định: '<tên video không đuôi>_ket_qua'")
    ap.add_argument("--mode", choices=["interval", "threshold"], default="interval",
                    help="'interval' (mặc định): KHÔNG lọc ngưỡng, mỗi đoạn --interval giây lấy "
                         "--per-interval frame ổn định nhất + 1 frame kém nhất -> <out>/interval_mode/. "
                         "'threshold': lọc theo ngưỡng cứng, xuất TẤT CẢ frame đã phân loại "
                         "stable/unstable -> <out>/threshold_mode/.")
    ap.add_argument("--interval", type=float, default=3.0,
                    help="[mode=interval] Độ dài mỗi đoạn thời gian (giây, mặc định 3s). "
                         "Đặt 0 để tắt và dùng chế độ top-N toàn video.")
    ap.add_argument("--per-interval", type=int, default=1,
                    help="[mode=interval] Số nhóm con chia đều (theo SỐ LƯỢNG frame) trong MỖI "
                         "đoạn --interval, mỗi nhóm con lấy 1 frame ổn định nhất (mặc định 1). "
                         "Vd --interval 1 --per-interval 5 -> mỗi giây chia 5 nhóm frame liên "
                         "tiếp, lấy 5 frame trải đều dọc đoạn.")
    ap.add_argument("--top", type=int, default=30,
                    help="[mode=interval] Chỉ dùng khi --interval 0: số frame ổn định nhất muốn lấy")
    ap.add_argument("--every", type=int, default=1,
                    help="Chỉ xét mỗi N frame (giảm thời gian xử lý)")
    ap.add_argument("--detector", choices=["orb", "sift"], default="orb",
                    help="Bộ phát hiện feature (orb nhanh, sift chính xác hơn)")
    ap.add_argument("--max-features", type=int, default=1000)
    ap.add_argument("--min-gap", type=int, default=0,
                    help="[mode=interval] Khoảng cách frame tối thiểu giữa 2 kết quả stable "
                         "(tránh trùng cảnh)")
    ap.add_argument("--no-unstable", action="store_true",
                    help="Không xuất ảnh nhóm unstable (mode=interval: bỏ frame kém nhất mỗi "
                         "đoạn; mode=threshold: chỉ lưu ảnh nhóm đạt ngưỡng, KHÔNG lưu ảnh nhóm "
                         "không đạt) - mặc định có xuất cả 2 nhóm để đối chứng trực quan")
    ap.add_argument("--no-overlay", action="store_true",
                    help="Tắt chèn translation/rotation/scale/motion/sharpness lên ảnh "
                         "xuất ra (mặc định có chèn, màu xanh=ổn định, đỏ=không ổn định)")
    ap.add_argument("--debug-video", action="store_true",
                    help="Xuất thêm 1 video debug: mọi frame đã đo được overlay điểm số "
                         "xanh/đỏ theo thời gian thực (nặng, tắt theo mặc định)")
    ap.add_argument("--debug-video-out", default=None,
                    help="Đường dẫn file video debug (mặc định: <out>/debug_video.mp4)")
    # Ngưỡng cứng - CHỈ áp dụng khi --mode threshold (interval mode chỉ xếp hạng theo điểm).
    ap.add_argument("--max-translation", type=float, default=2.63,
                    help="[mode=threshold] Ngưỡng translation tối đa (px, mặc định 2.63 - "
                         "Otsu log-space, xem CHON_NGUONG_CUOI_CUNG.md)")
    ap.add_argument("--max-rotation", type=float, default=0.27,
                    help="[mode=threshold] Ngưỡng |rotation| tối đa (độ, mặc định 0.27 - Otsu log-space)")
    ap.add_argument("--scale-tol", type=float, default=0.018,
                    help="[mode=threshold] Ngưỡng |scale-1| tối đa (mặc định 0.018 - Otsu log-space, "
                         "đã winsorize outlier ước lượng thất bại)")
    ap.add_argument("--sharp-window", type=int, default=72,
                    help="Kích thước cửa sổ rolling (frame) để tính ngưỡng sharpness "
                         "CỤC BỘ theo thời gian, thay vì 1 ngưỡng cố định cho cả video "
                         "(mặc định 72 frame ~2.4s @30fps - xem merge_data.ipynb)")
    ap.add_argument("--sharp-ratio", type=float, default=0.5,
                    help="Hệ số nhân với baseline cục bộ để ra ngưỡng sharpness")
    args = ap.parse_args()

    if args.out is None:
        video_stem = os.path.splitext(os.path.basename(args.video))[0]
        args.out = f"{video_stem}_ket_qua"
    print(f"[i] Thư mục output: {args.out}")

    metrics, fps = extract_stable_frames(
        args.video, detector=args.detector, every=args.every,
        max_features=args.max_features,
    )
    if not metrics:
        print("[!] Không đọc được frame nào.")
        return

    compute_scores(metrics)
    # Ngưỡng sharpness CỤC BỘ theo thời gian (rolling), gán riêng cho từng frame
    # (m.sharp_thresh) - dùng chung cho overlay/debug video ở CẢ 2 chế độ.
    compute_rolling_sharp_thresh(metrics, window_frames=args.sharp_window, ratio=args.sharp_ratio)
    save_report(metrics, args.out)

    if args.mode == "interval":
        run_interval_mode(metrics, args)
    else:
        run_threshold_mode(metrics, args)


if __name__ == "__main__":
    main()
