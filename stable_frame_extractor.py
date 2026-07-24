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

Cách dùng:
    # Mặc định: cứ mỗi 3 giây lấy 1 frame ổn định nhất
    python stable_frame_extractor.py input.mp4 --out stable_frames
    # Mỗi 5 giây lấy 3 frame ổn định nhất, cách nhau tối thiểu 10 frame
    python stable_frame_extractor.py input.mp4 --interval 5 --per-interval 3 --min-gap 10
    # Tắt chế độ theo giây, quay lại top-N toàn video
    python stable_frame_extractor.py input.mp4 --interval 0 --top 30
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
        Trả về (translation_px, rotation_deg, scale, n_inliers).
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

        return translation, rotation, scale, n_inliers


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
                translation, rotation, scale, inl = est
                metrics.append(FrameMetrics(
                    index=idx, timestamp=timestamp,
                    translation=translation, rotation=rotation, scale=scale,
                    sharpness=sharp, inliers=inl, frame=None,
                ))

        prev_gray = gray
        if idx % 100 == 0:
            print(f"    ...đã xử lý frame {idx}", end="\r")

    cap.release()
    print(f"\n[i] Đã đo {len(metrics)} frame.")
    return metrics, fps


# ----------------------------------------------------------------------------
# Lọc frame ổn định theo ngưỡng "cứng"
# ----------------------------------------------------------------------------
def filter_by_threshold(
    metrics: list[FrameMetrics],
    max_translation: float = 3.0,
    max_rotation: float = 1.0,
    scale_tol: float = 0.03,
    min_sharpness_ratio: float = 0.5,
) -> list[FrameMetrics]:
    """
    Giữ frame thoả: translation ~ 0, rotation ~ 0, scale ~ 1, và đủ nét.
    min_sharpness_ratio: ngưỡng độ nét = median * ratio (loại frame nhoè).
    """
    if not metrics:
        return []
    sharp_median = float(np.median([m.sharpness for m in metrics]))
    sharp_thresh = sharp_median * min_sharpness_ratio

    kept = [
        m for m in metrics
        if m.translation <= max_translation
        and abs(m.rotation) <= max_rotation
        and abs(m.scale - 1.0) <= scale_tol
        and m.sharpness >= sharp_thresh
    ]
    return kept


# ----------------------------------------------------------------------------
# Xuất kết quả
# ----------------------------------------------------------------------------
def select_per_interval(
    metrics: list[FrameMetrics],
    interval_s: float,
    n_per_interval: int = 1,
    min_gap: int = 0,
    min_sharpness_ratio: float = 0.0,
) -> list[FrameMetrics]:
    """
    Chia video thành các đoạn dài `interval_s` giây; mỗi đoạn chọn `n_per_interval`
    frame ổn định nhất (theo stability_score) -> "mỗi N giây lấy K frame ổn định nhất".

    n_per_interval: số frame lấy trong mỗi đoạn (K). K=1 -> lấy 1 frame/đoạn.
    min_gap: khoảng cách frame tối thiểu giữa các frame chọn TRONG cùng một đoạn,
             để K frame không nằm sát nhau (gần như trùng). 0 = không ràng buộc.
    min_sharpness_ratio > 0: bỏ qua frame nhoè hơn (median × ratio) khi chọn;
             nếu cả đoạn đều bị loại thì vẫn lấy theo điểm để không bỏ trống đoạn.
    """
    if not metrics or interval_s <= 0:
        return []
    k = max(1, int(n_per_interval))

    sharp_thresh = 0.0
    if min_sharpness_ratio > 0:
        sharp_thresh = float(np.median([m.sharpness for m in metrics])) * min_sharpness_ratio

    # Gom frame vào các "rổ" theo mốc thời gian: bucket = floor(timestamp / interval)
    buckets: dict[int, list[FrameMetrics]] = {}
    for m in metrics:
        b = int(m.timestamp // interval_s)
        buckets.setdefault(b, []).append(m)

    selected: list[FrameMetrics] = []
    for b in sorted(buckets):
        group = buckets[b]
        sharp_enough = [m for m in group if m.sharpness >= sharp_thresh]
        pool = sharp_enough if sharp_enough else group  # tránh bỏ trống đoạn
        # Xếp hạng theo điểm ổn định rồi lấy tối đa K frame trong đoạn
        ranked = sorted(pool, key=lambda m: m.stability_score, reverse=True)
        chosen: list[FrameMetrics] = []
        for m in ranked:
            if min_gap > 0 and any(abs(m.index - c.index) < min_gap for c in chosen):
                continue  # quá sát frame đã chọn trong đoạn -> bỏ qua
            chosen.append(m)
            if len(chosen) >= k:
                break
        selected.extend(chosen)
    return selected


def save_frames(
    selected: list[FrameMetrics], out_dir: str, video_path: str
) -> None:
    """
    Lưu các frame đã chọn ra ảnh full-resolution.

    Vì pass đo KHÔNG giữ ảnh trong RAM (tiết kiệm bộ nhớ), ta đọc lại video
    tuần tự đúng một lượt và bắt các frame có index nằm trong danh sách chọn.
    Đọc tuần tự (không seek) đảm bảo lấy đúng frame với mọi codec.
    """
    os.makedirs(out_dir, exist_ok=True)
    # index -> (rank, metric) để đặt tên và tra cứu nhanh
    wanted = {m.index: (rank, m)
              for rank, m in enumerate(sorted(selected, key=lambda x: x.index))}
    if not wanted:
        print("[!] Không có frame nào để lưu.")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở lại được video để lưu frame: {video_path}")

    last_idx = max(wanted)
    saved = 0
    idx = -1
    while saved < len(wanted):
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx in wanted:
            rank, m = wanted[idx]
            name = f"stable_{rank:03d}_f{m.index:06d}_t{m.timestamp:07.2f}s.jpg"
            cv2.imwrite(os.path.join(out_dir, name), frame,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved += 1
        if idx >= last_idx:
            break
    cap.release()
    print(f"[i] Đã lưu {saved}/{len(wanted)} frame vào: {out_dir}")


def save_report(metrics: list[FrameMetrics], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "metrics_report.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "index", "timestamp_s", "translation_px", "rotation_deg",
            "scale", "sharpness", "inliers", "motion_score", "stability_score",
        ])
        for m in metrics:
            writer.writerow([
                m.index, f"{m.timestamp:.3f}", f"{m.translation:.4f}",
                f"{m.rotation:.4f}", f"{m.scale:.5f}", f"{m.sharpness:.2f}",
                m.inliers, f"{m.motion_score:.4f}", f"{m.stability_score:.4f}",
            ])
    print(f"[i] Đã ghi báo cáo: {path}")


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Trích xuất frame ổn định nhất từ POV video (Feature Matching + Homography)."
    )
    ap.add_argument("video", help="Đường dẫn video đầu vào")
    ap.add_argument("--out", default="stable_frames", help="Thư mục xuất frame")
    ap.add_argument("--interval", type=float, default=3.0,
                    help="Độ dài mỗi đoạn thời gian (giây) để lấy frame (mặc định 3s). "
                         "Đặt 0 để tắt và dùng chế độ top-N toàn video.")
    ap.add_argument("--per-interval", type=int, default=1,
                    help="Số frame ổn định nhất lấy trong MỖI đoạn thời gian (mặc định 1)")
    ap.add_argument("--top", type=int, default=30,
                    help="Chỉ dùng khi --interval 0: số frame ổn định nhất muốn lấy")
    ap.add_argument("--every", type=int, default=1,
                    help="Chỉ xét mỗi N frame (giảm thời gian xử lý)")
    ap.add_argument("--detector", choices=["orb", "sift"], default="orb",
                    help="Bộ phát hiện feature (orb nhanh, sift chính xác hơn)")
    ap.add_argument("--max-features", type=int, default=1000)
    ap.add_argument("--min-gap", type=int, default=0,
                    help="Khoảng cách frame tối thiểu giữa 2 kết quả (tránh trùng cảnh)")
    # Ngưỡng lọc cứng (tuỳ chọn). Nếu không đặt -> chỉ xếp hạng theo điểm.
    ap.add_argument("--use-threshold", action="store_true",
                    help="Lọc theo ngưỡng cứng trước khi xếp hạng")
    ap.add_argument("--max-translation", type=float, default=3.0)
    ap.add_argument("--max-rotation", type=float, default=1.0)
    ap.add_argument("--scale-tol", type=float, default=0.03)
    args = ap.parse_args()

    metrics, fps = extract_stable_frames(
        args.video, detector=args.detector, every=args.every,
        max_features=args.max_features,
    )
    if not metrics:
        print("[!] Không đọc được frame nào.")
        return

    compute_scores(metrics)
    save_report(metrics, args.out)

    pool = metrics
    if args.use_threshold:
        pool = filter_by_threshold(
            metrics,
            max_translation=args.max_translation,
            max_rotation=args.max_rotation,
            scale_tol=args.scale_tol,
        )
        print(f"[i] Sau lọc ngưỡng cứng: {len(pool)}/{len(metrics)} frame đạt.")
        if not pool:
            print("[!] Không frame nào đạt ngưỡng, chuyển sang xếp hạng toàn bộ.")
            pool = metrics

    selected: list[FrameMetrics]
    if args.interval > 0:
        # Chế độ chính: mỗi `interval` giây lấy `per_interval` frame ổn định nhất.
        selected = select_per_interval(
            pool, args.interval,
            n_per_interval=args.per_interval, min_gap=args.min_gap,
        )
        print(f"[i] Chế độ mỗi {args.interval:g}s/{args.per_interval} frame "
              f"-> chọn {len(selected)} frame.")
    else:
        # Chế độ top-N toàn video (khi --interval 0).
        ranked = sorted(pool, key=lambda m: m.stability_score, reverse=True)
        selected = []
        if args.min_gap > 0:
            for m in ranked:
                if all(abs(m.index - s.index) >= args.min_gap for s in selected):
                    selected.append(m)
                if len(selected) >= args.top:
                    break
        else:
            selected = ranked[:args.top]

    # Sắp lại theo thứ tự thời gian khi lưu
    selected.sort(key=lambda m: m.index)
    save_frames(selected, args.out, args.video)

    print("\n=== Top frame ổn định ===")
    for m in selected[:min(10, len(selected))]:
        print(f"  f{m.index:6d} t={m.timestamp:6.2f}s | "
              f"trans={m.translation:7.2f}px rot={m.rotation:6.2f}° "
              f"scale={m.scale:5.3f} sharp={m.sharpness:8.1f} "
              f"score={m.stability_score:6.3f}")


if __name__ == "__main__":
    main()
