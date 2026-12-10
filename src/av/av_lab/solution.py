"""Day 24 · Nhánh AV · Phần bạn tự viết (TODO 1–8 và BONUS).

Mỗi TODO nằm giữa hai dòng ``# BEGIN TODO n`` / ``# END TODO n``. Chỉ sửa phần thân giữa hai dòng
đó; chữ ký hàm, docstring và tên hàm giữ nguyên vì ``scaffold.py``, ``experiments.py`` và bộ test gọi
đúng các tên này.

Quy ước dùng chung:

* trạng thái mục tiêu ``x4 = [x, y, vx, vy]`` trong hệ toạ độ thế giới (mô hình vận tốc không đổi, CV);
* tư thế xe ego ``ego = (ex, ey, eyaw, evx, evy)`` (vị trí, hướng, vận tốc trong hệ thế giới);
* radar đo ``[r, bearing, range_rate]``, camera đo ``[r, bearing]``; bearing đo so với hướng xe ego,
  dương ngược chiều kim đồng hồ, luôn gói về ``[-pi, pi)``;
* dự đoán quỹ đạo cho 12 thời điểm 0.5, 1.0, …, 6.0 s (``HORIZONS``).

Chỉ dùng NumPy (và các hàm tiện ích có sẵn trong ``avsim``).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from avsim.assign import hungarian_numpy
from avsim.metrics import chi2_ppf

__all__ = [
    "HORIZONS", "wrap_angle",
    "cv_transition", "process_noise",
    "h_polar", "H_polar", "joseph_update",
    "nis_statistic", "nis_consistency", "innovation_whiteness",
    "gate_and_associate",
    "estimate_time_offset",
    "predict_cv", "estimate_turn_rate", "predict_ctrv",
    "predict_multimodal", "brier_min_fde",
    "diagnose",
    "ci_fuse", "oosm_reprocess", "cusum",
]

HORIZONS = np.arange(1, 13) * 0.5  # 0.5 … 6.0 s


def wrap_angle(a):
    """Gói góc (rad) về ``[-pi, pi)``; nhận số hoặc mảng."""
    return (np.asarray(a, float) + math.pi) % (2 * math.pi) - math.pi


# =============================================================================== TODO 1
def cv_transition(dt: float) -> np.ndarray:
    """Ma trận chuyển trạng thái F (4×4) của mô hình vận tốc không đổi sau bước ``dt`` giây.

    ``x_{k+1} = F x_k`` với ``x = [x, y, vx, vy]``.
    """
    # BEGIN TODO 1
    F = np.asarray(
        [[1, 0, dt, 0],
         [0, 1, 0, dt],
         [0, 0, 1, 0],
         [0, 0, 0, 1]]
    )
    return F
    # END TODO 1


def process_noise(dt: float, sigma_a: float) -> np.ndarray:
    """Nhiễu quá trình Q (4×4) của mô hình gia tốc trắng rời rạc.

    Gia tốc là nhiễu trắng độ lệch chuẩn ``sigma_a`` (m/s²) trên mỗi trục, giữ không đổi trong bước
    ``dt``. Với ``q = sigma_a²``: khối vị trí ``q dt⁴/4``, khối chéo vị trí–vận tốc ``q dt³/2``,
    khối vận tốc ``q dt²``; hai trục x, y độc lập. Q phải đối xứng và nửa xác định dương.
    """
    # BEGIN TODO 1

    deltas = np.asarray([
        [dt**4 / 4, 0, dt**3 / 2, 0],
        [0, dt**4 / 4, 0, dt**3 / 2],
        [dt**3 / 2, 0, dt**2, 0],
        [0, dt**3 / 2, 0, dt**2]
    ])
    Q = sigma_a**2 * deltas
    return Q
    # END TODO 1


# =============================================================================== TODO 2
def h_polar(x4, ego, m: int = 3) -> np.ndarray:
    """Phép đo dự đoán của radar (``m = 3``) hoặc camera (``m = 2``) cho trạng thái ``x4``.

    Returns:
        ``[r, bearing, range_rate][:m]`` với ``r`` khoảng cách ego–mục tiêu, ``bearing`` góc nhìn so với
        hướng xe ego (đã gói về ``[-pi, pi)``), ``range_rate`` vận tốc tương đối chiếu lên đường ngắm.
    """
    # BEGIN TODO 2
    x, y, vx, vy = x4
    ex, ey, eyaw, evx, evy = ego

    dx = x - ex
    dy = y - ey

    r = np.sqrt(dx**2 + dy**2)
    bearing = np.arctan2(dy, dx) - eyaw
    bearing = (bearing + np.pi) % (2*np.pi) - np.pi

    dvx = vx - evx
    dvy = vy - evy

    range_rate = (dx*dvx + dy*dvy) / np.sqrt(dx**2 + dy**2)
    
    return np.array([r, bearing, range_rate])[:m]

    # END TODO 2


def H_polar(x4, ego, m: int = 3) -> np.ndarray:
    """Jacobian ``∂h/∂x`` (m×4) của :func:`h_polar` tại ``x4`` (đạo hàm giải tích, không sai phân)."""
    # BEGIN TODO 2
    x, y, vx, vy = x4
    ex, ey, eyaw, evx, evy = ego

    dx = x - ex
    dy = y - ey

    dvx = vx - evx
    dvy = vy - evy

    r = max(np.hypot(dx, dy), 1e-6)
    s = dx * dvx + dy * dvy

    H = np.array([
        [dx/r, dy/r, 0, 0],
        [-dy/r**2, dx/r**2, 0, 0],

        [dvx/r - s*dx/r**3,
         dvy/r - s*dy/r**3,
         dx/r,
         dy/r]
    ])

    return H[:m, :]
    # END TODO 2


def joseph_update(x, P, z, z_hat, H, R, angle_index=1):
    """Một bước cập nhật EKF dạng Joseph.

    Args:
        x: Trạng thái trước cập nhật ``(n,)``.
        P: Hiệp phương sai trước cập nhật ``(n, n)``.
        z: Phép đo ``(m,)``.
        z_hat: Phép đo dự đoán ``h(x)`` ``(m,)``.
        H: Jacobian ``(m, n)``.
        R: Hiệp phương sai nhiễu đo ``(m, m)``.
        angle_index: Chỉ số thành phần góc trong phép đo cần gói về ``[-pi, pi)`` (``None`` nếu không có).

    Returns:
        ``(x_new, P_new, nu, S)``: trạng thái và hiệp phương sai sau cập nhật, innovation ``nu = z − z_hat``
        (đã gói góc) và hiệp phương sai innovation ``S = H P Hᵀ + R``. ``P_new`` phải đối xứng.
    """
    # BEGIN TODO 2
    # 1. Innovation
    nu = np.asarray(z) - np.asarray(z_hat)

    # 2. Angle normalization
    if angle_index is not None:
        nu[angle_index] = (
            nu[angle_index] + np.pi
        ) % (2 * np.pi) - np.pi

    # 3. Innovation covariance
    S = H @ P @ H.T + R

    # 4. Kalman gain
    K = np.linalg.solve(S.T, (P @ H.T).T).T

    # 5. State update
    x_new = x + K @ nu

    # 6. Joseph covariance update
    I = np.eye(len(x))
    A = I - K @ H

    P_new = A @ P @ A.T + K @ R @ K.T

    # 7. Enforce symmetry
    P_new = (P_new + P_new.T) / 2

    return x_new, P_new, nu, S
    # END TODO 2


# =============================================================================== TODO 3
def nis_statistic(nu, S) -> float:
    """Normalised innovation squared ``nuᵀ S⁻¹ nu`` (giải hệ, không nghịch đảo ma trận)."""
    # BEGIN TODO 3
    return float(nu.T @ np.linalg.solve(S, nu))

    # END TODO 3


def nis_consistency(nis, dof: int, alpha: float = 0.05) -> dict:
    """Kiểm tra một chuỗi NIS có phù hợp phân phối χ²(``dof``) không.

    Returns:
        dict ``mean`` (trung bình NIS), ``mean_per_dof`` (= mean/dof, kỳ vọng ≈ 1), ``lo``/``hi`` (biên
        hai phía mức ``alpha`` cho MỘT giá trị NIS, ví dụ dof = 2: [0.051, 7.378]), ``frac_inside`` (tỉ lệ
        giá trị nằm trong ``[lo, hi]``, kỳ vọng ≈ 1 − alpha) và ``n``. Bỏ qua giá trị NaN.
    """
    # BEGIN TODO 3
    nis = np.asarray(nis, dtype=float)
    nis = nis[~np.isnan(nis)]

    n = len(nis)
    lo = chi2_ppf(alpha / 2, dof)
    hi = chi2_ppf(1 - alpha / 2, dof)

    mean = np.mean(nis) if n else np.nan

    frac_inside = (
        np.mean((nis >= lo) & (nis <= hi))
        if n else np.nan
    )

    return {
        "mean": float(mean),
        "mean_per_dof": float(mean / dof),
        "lo": float(lo),
        "hi": float(hi),
        "frac_inside": float(frac_inside),
        "n": n
    }    # END TODO 3


def innovation_whiteness(nu, max_lag: int = 20) -> dict:
    """Kiểm tra innovation (chuẩn hoá, một chiều, theo thứ tự thời gian của MỘT track) có trắng không.

    Tự tương quan mẫu chuẩn hoá ``rho[k] = Σ e_t e_{t+k} / Σ e_t²`` (sau khi trừ trung bình) cho
    ``k = 1..max_lag``; với chuỗi trắng dài ``N``, mỗi ``rho[k]`` nằm trong ``±1.96/√N`` với xác suất ≈ 95 %.

    Returns:
        dict ``rho (max_lag,)``, ``bound``, ``n_outside`` (số lag vượt biên), ``white`` (``False`` khi
        ``n_outside >= 4`` trên 20 lag; tổng quát: ``n_outside >= ceil(0.2 · max_lag)``).
    """
    # BEGIN TODO 3
    nu = np.asarray(nu, dtype=float)
    N = len(nu)

    # Remove the mean
    e = nu - np.mean(nu)

    # Denominator of autocorrelation
    denominator = np.sum(e**2)

    # Calculate autocorrelation for each lag
    rho = np.array([
        np.sum(e[:-k] * e[k:]) / denominator
        for k in range(1, max_lag + 1)
    ])

    # Approximate 95% confidence bound
    bound = 1.96 / np.sqrt(N)

    # Number of autocorrelations outside the bound
    n_outside = int(np.sum(np.abs(rho) > bound))

    # Whiteness criterion
    threshold = int(np.ceil(0.2 * max_lag))
    white = n_outside < threshold

    return {
        "rho": rho,
        "bound": float(bound),
        "n_outside": n_outside,
        "white": bool(white)
    }    
    # END TODO 3


# =============================================================================== TODO 4
def gate_and_associate(cost, gate: float):
    """Gating χ² rồi ghép tối ưu (Hungarian) giữa track và phép đo.

    Args:
        cost: ``(n_tracks, n_meas)`` khoảng cách Mahalanobis bình phương (có thể chứa ``inf``).
        gate: Ngưỡng chấp nhận, ví dụ ``chi2_ppf(0.99, m)`` (9.21 với m = 2, 11.34 với m = 3).

    Returns:
        ``(pairs, unmatched_tracks, unmatched_meas)``: ``pairs`` là list ``(i_track, j_meas)``, chỉ gồm cặp
        có ``cost <= gate``; một cặp bị loại vì gate thì cả hai phía đều thành "chưa ghép". Ma trận có thể
        không vuông hoặc rỗng. Dùng ``avsim.assign.hungarian_numpy`` (không cần SciPy).
    """
    # BEGIN TODO 4
    cost = np.asarray(cost, dtype=float)
    n, m = cost.shape
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))

    # Cặp ngoài gate (kể cả inf) thay bằng chi phí rất lớn nhưng hữu hạn: Hungarian vẫn chạy được,
    # và cặp ngoài gate không bao giờ rẻ hơn việc ghép thêm một cặp trong gate.
    valid = np.isfinite(cost) & (cost <= gate)
    big = (gate + 1.0) * (min(n, m) + 1) + 1.0
    c = np.where(valid, cost, big)

    rows, cols = hungarian_numpy(c)
    pairs = [(int(i), int(j)) for i, j in zip(rows, cols) if valid[i, j]]

    matched_t = {i for i, _ in pairs}
    matched_m = {j for _, j in pairs}
    unmatched_tracks = [i for i in range(n) if i not in matched_t]
    unmatched_meas = [j for j in range(m) if j not in matched_m]
    return pairs, unmatched_tracks, unmatched_meas
    # END TODO 4


# =============================================================================== TODO 5
def estimate_time_offset(run, taus=None) -> dict:
    """Ước lượng độ trễ thêm ``tau`` (s) của một cảm biến bằng cách quét NIS.

    Args:
        run: Hàm ``run(tau) -> array`` trả về các giá trị NIS/dof của cảm biến cần kiểm tra (được giám sát
            thụ động, không kéo track) sau khi đã trừ ``tau`` khỏi time stamp của nó. ``scaffold.nis_scan_runner``
            tạo sẵn hàm này từ dữ liệu.
        taus: Các giá trị thử (s); mặc định 0, 0.05, …, 0.6.

    Returns:
        dict ``tau`` (ước lượng), ``taus`` và ``score`` (thống kê đã dùng cho từng ``tau``).

    Ý tưởng: dữ liệu cũ nhưng mang time stamp hiện tại làm mục tiêu trông như ở vị trí cũ, nên NIS lớn;
    trừ đúng ``tau`` thì innovation nhỏ nhất. Chọn ``tau`` cực tiểu hoá thống kê, rồi tinh chỉnh bằng
    parabol qua ba điểm quanh cực tiểu.
    """
    # BEGIN TODO 5
    if taus is None:
        taus = np.round(np.arange(13) * 0.05, 10)  # 0, 0.05, …, 0.6
    taus = np.asarray(taus, dtype=float)

    # Thống kê cho mỗi tau: trung vị NIS/dof (bền với outlier hơn trung bình).
    score = np.full(len(taus), np.inf)
    for k, tau in enumerate(taus):
        v = np.asarray(run(float(tau)), dtype=float)
        v = v[np.isfinite(v)]
        if v.size:
            score[k] = float(np.median(v))

    i = int(np.argmin(score))
    tau_hat = float(taus[i])

    # Tinh chỉnh parabol qua ba điểm (chỉ khi cực tiểu nằm bên trong lưới).
    if 0 < i < len(taus) - 1 and np.all(np.isfinite(score[i - 1:i + 2])):
        x0, x1, x2 = taus[i - 1:i + 2]
        y0, y1, y2 = score[i - 1:i + 2]
        denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
        a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
        b = (x2**2 * (y0 - y1) + x1**2 * (y2 - y0) + x0**2 * (y1 - y2)) / denom
        if a > 0:
            vertex = -b / (2 * a)
            tau_hat = float(np.clip(vertex, x0, x2))

    return {"tau": tau_hat, "taus": taus, "score": score}
    # END TODO 5


# =============================================================================== TODO 6
def predict_cv(x4, times=HORIZONS) -> np.ndarray:
    """Dự đoán vận tốc không đổi: vị trí ``(H, 2)`` tại các thời điểm ``times``."""
    # BEGIN TODO 6
    x4 = np.asarray(x4, dtype=float)
    t = np.asarray(times, dtype=float)[:, None]
    return x4[None, :2] + t * x4[None, 2:4]
    # END TODO 6


def estimate_turn_rate(vel_hist, dt: float, window: float = 1.0) -> float:
    """Tốc độ quay ω (rad/s) từ lịch sử vận tốc ``(n, 2)`` cách nhau ``dt`` giây.

    Lấy thay đổi hướng (đã gói góc) giữa mẫu cuối và mẫu cách đó ``window`` giây, chia cho thời gian.
    Trả 0 khi lịch sử quá ngắn hoặc một trong hai tốc độ < 1 m/s (hướng không xác định).
    """
    # BEGIN TODO 6
    v = np.asarray(vel_hist, dtype=float).reshape(-1, 2)
    k = int(round(window / dt))
    if k < 1 or len(v) < k + 1:
        return 0.0
    a, b = v[-1 - k], v[-1]
    if np.hypot(*a) < 1.0 or np.hypot(*b) < 1.0:
        return 0.0
    dyaw = wrap_angle(math.atan2(b[1], b[0]) - math.atan2(a[1], a[0]))
    return float(dyaw / (k * dt))
    # END TODO 6


def predict_ctrv(x4, omega: float, tau: float = 3.0, times=HORIZONS) -> np.ndarray:
    """Dự đoán tốc độ quay và vận tốc không đổi (CTRV), ω giảm dần với hằng số thời gian ``tau``.

    Hướng ``yaw(t) = yaw0 + ω·tau·(1 − e^{−t/tau})`` (``tau = inf`` là CTRV sách giáo khoa), tốc độ giữ
    nguyên; tích phân số bước 0.05 s (điểm giữa). Với ω = 0 kết quả trùng :func:`predict_cv`.

    Returns:
        ``(H, 2)`` vị trí.
    """
    # BEGIN TODO 6
    x4 = np.asarray(x4, dtype=float)
    times = np.asarray(times, dtype=float)
    speed = math.hypot(x4[2], x4[3])
    yaw0 = math.atan2(x4[3], x4[2])

    def yaw_at(t):
        if math.isinf(tau):
            return yaw0 + omega * t
        return yaw0 + omega * tau * (1.0 - math.exp(-t / tau))

    out = np.zeros((len(times), 2))
    px, py, t, step = float(x4[0]), float(x4[1]), 0.0, 0.05
    for i, t_target in enumerate(times):
        while t < t_target - 1e-12:
            h = min(step, t_target - t)
            yaw_mid = yaw_at(t + 0.5 * h)  # điểm giữa
            px += speed * math.cos(yaw_mid) * h
            py += speed * math.sin(yaw_mid) * h
            t += h
        out[i] = px, py
    return out
    # END TODO 6


# =============================================================================== TODO 7
def predict_multimodal(x4, road, times=HORIZONS, t_change: float = 3.5, prior=(0.8, 0.1, 0.1),
                       v_lat: float = 0.6, sigma_vd: float = 0.4):
    """Ba mode bám làn: giữ làn, đổi sang làn trái, đổi sang làn phải.

    Chiếu ``x4`` lên đường (``road.project`` → ``s, d, ryaw``), tách vận tốc dọc ``vs`` và ngang ``vd``.
    Mỗi mode đi dọc đường với ``s + vs·t`` và dịch ngang theo đa thức bậc 5 (smoothstep
    ``u³(10 − 15u + 6u²)``, ``u = min(t/T, 1)``) từ ``d`` hiện tại tới tâm làn đích:

    * mode 0 giữ làn: tâm làn hiện tại, ``T = 2`` s;
    * mode 1 đổi trái (làn chỉ số lớn hơn, ``d`` dương hơn), ``T = t_change``;
    * mode 2 đổi phải, ``T = t_change``.

    Xác suất: ``prior`` nhân với hợp lý Gauss của ``vd`` (trung bình 0, ``+v_lat``, ``−v_lat``; độ lệch
    ``sigma_vd``), rồi chuẩn hoá. Làn không tồn tại có xác suất 0 (mode đó trùng mode giữ làn).

    Returns:
        ``(modes (3, H, 2), prob (3,))`` với ``prob.sum() == 1``.
    """
    # BEGIN TODO 7
    x4 = np.asarray(x4, dtype=float)
    t = np.asarray(times, dtype=float)
    s0, d0, ryaw = road.project(x4[0], x4[1])
    c, sn = math.cos(ryaw), math.sin(ryaw)
    vs = x4[2] * c + x4[3] * sn       # vận tốc dọc đường
    vd = -x4[2] * sn + x4[3] * c      # vận tốc ngang (dương sang trái)
    lane = int(road.lane_index(d0))

    def smooth(u):
        return u**3 * (10 - 15 * u + 6 * u**2)

    def path(d_target, T):
        u = np.minimum(t / T, 1.0)
        d = d0 + (d_target - d0) * smooth(u)
        x, y, _ = road.to_xy(s0 + vs * t, d)
        return np.stack([x, y], axis=1)

    keep = path(float(road.lane_d(lane)), 2.0)
    modes = [keep]
    exists = [True]
    for target in (lane + 1, lane - 1):  # trái (d dương hơn), phải
        if 0 <= target < road.lanes:
            modes.append(path(float(road.lane_d(target)), t_change))
            exists.append(True)
        else:
            modes.append(keep.copy())
            exists.append(False)

    mu = np.array([0.0, v_lat, -v_lat])
    like = np.exp(-0.5 * ((vd - mu) / sigma_vd) ** 2)
    prob = np.asarray(prior, dtype=float) * like * np.asarray(exists, dtype=float)
    total = prob.sum()
    if total <= 0 or not np.isfinite(total):  # vd quá lệch: rơi về prior trên các làn tồn tại
        prob = np.asarray(prior, dtype=float) * np.asarray(exists, dtype=float)
        total = prob.sum()
    return np.stack(modes), prob / total
    # END TODO 7


def brier_min_fde(modes, prob, gt) -> dict:
    """minFDE và brier-minFDE của một dự đoán đa mode.

    Args:
        modes: ``(M, H, 2)``.
        prob: ``(M,)`` xác suất các mode.
        gt: ``(H, 2)`` quỹ đạo thật.

    Returns:
        dict ``min_fde`` (sai số điểm cuối nhỏ nhất qua các mode), ``best`` (chỉ số mode đó) và
        ``brier_min_fde = min_fde + (1 − p_best)²``. Đổi xác suất thì brier đổi, minFDE không đổi.
    """
    # BEGIN TODO 7
    modes = np.asarray(modes, dtype=float)
    prob = np.asarray(prob, dtype=float)
    gt = np.asarray(gt, dtype=float)
    fde = np.linalg.norm(modes[:, -1, :] - gt[-1], axis=1)
    best = int(np.argmin(fde))
    min_fde = float(fde[best])
    return {"min_fde": min_fde, "best": best,
            "brier_min_fde": float(min_fde + (1.0 - prob[best]) ** 2)}
    # END TODO 7


# =============================================================================== TODO 8
def diagnose(meas: dict, rows: dict) -> dict:
    """Tìm cảm biến lỗi, loại lỗi và thời điểm bắt đầu.

    Args:
        meas: Luồng đo (``t``, ``sensor`` …) từ ``Scenario.measurements()``.
        rows: Innovation "bỏ-một-cảm-biến" (leave-one-out) theo mã cảm biến 0/1/2, do
            ``scaffold.loo_innovations`` tạo: mỗi phần tử là dict ``t (n,)`` (đã sắp xếp), ``nu (n, m)``
            innovation thô, ``sd (n, m)`` độ lệch chuẩn dự đoán, ``g (n, m)`` đạo hàm theo thời gian của
            phép đo dự đoán (dữ liệu cũ ``tau`` giây ≈ ``z_hat + tau·g``), ``z_hat (n, m)``.

    Returns:
        dict ``sensor`` (``'lidar' | 'radar' | 'camera'``), ``type`` (``'bias' | 'latency' | 'dropout'``),
        ``onset`` (s), ``score`` (> 1 là có lỗi), ``code`` (0/1/2), ``estimate`` (bias: dict ``bias (3,)``
        + ``scale``; latency: ``tau`` giây; dropout: ``None``) và ``candidates`` (mọi giả thuyết vượt ngưỡng,
        điểm giảm dần).

    Gợi ý thuật toán:

    1. dropout: khoảng trống > 1 s giữa hai time stamp liên tiếp của một cảm biến;
    2. với từng cảm biến, chuẩn hoá ``nn = nu/sd`` và ``gn = g/sd``; với mỗi onset ứng viên ``i`` (dùng
       tổng tích luỹ ngược) tính thống kê GLR "bias" ``|Σ nn|²/n`` và "latency" ``(Σ gn·nn)²/Σ|gn|²``
       (chỉ khi ``tau = Σ gn·nn / Σ|gn|²`` nằm trong (0.1, 1) s); chia cho ngưỡng báo động giả để được
       ``score``; lấy giả thuyết điểm cao nhất.
    """
    # BEGIN TODO 8
    # Ngưỡng báo động giả chọn từ GLR trên seed tuning sạch (lag 0,10 s), thấp hơn lỗi thật nhỏ nhất (~475).
    DROPOUT_GAP_S = 1.0
    GLR_MIN_N = 20                     # số mẫu tối thiểu trước/sau onset ứng viên
    GLR_BIAS_THR = 150.0
    GLR_LAT_THR = 100.0

    names = ("lidar", "radar", "camera")
    cands = []

    # 1. dropout: khoảng trống > 1 s giữa hai time stamp liên tiếp của một cảm biến.
    t_all = np.asarray(meas.get("t", []), dtype=float)
    s_all = np.asarray(meas.get("sensor", []), dtype=int)
    for code in range(3):
        ts = np.unique(t_all[s_all == code])
        if len(ts) < 2:
            continue
        gaps = np.diff(ts)
        big = np.nonzero(gaps > DROPOUT_GAP_S)[0]
        if len(big):
            cands.append({"sensor": names[code], "type": "dropout", "code": code,
                          "onset": float(ts[big[0]]), "score": float(gaps.max() / DROPOUT_GAP_S),
                          "estimate": None})

    # 2. GLR bias / latency trên innovation leave-one-out, mọi onset ứng viên (tổng tích luỹ ngược).
    for code, r in (rows or {}).items():
        code = int(code)
        t = np.asarray(r["t"], dtype=float)
        if len(t) < 2 * GLR_MIN_N:
            continue
        nu = np.asarray(r["nu"], dtype=float)
        sd = np.asarray(r["sd"], dtype=float)
        g = np.asarray(r["g"], dtype=float)
        nn = np.nan_to_num(nu / sd)
        gn = np.nan_to_num(g / sd)
        m = nn.shape[1]

        rev = lambda a: np.cumsum(a[::-1], axis=0)[::-1]  # tổng từ i tới hết
        S_nn = rev(nn)                                    # (n, m)
        S_gnn = rev(np.sum(gn * nn, axis=1))              # (n,)
        S_gg = rev(np.sum(gn * gn, axis=1))               # (n,)
        cnt = len(t) - np.arange(len(t))

        valid = (cnt >= GLR_MIN_N) & (np.arange(len(t)) >= GLR_MIN_N)
        bias_stat = np.where(valid, np.sum(S_nn**2, axis=1) / cnt, -np.inf)
        with np.errstate(divide="ignore", invalid="ignore"):
            tau = S_gnn / S_gg
            lat_stat = S_gnn**2 / S_gg
        lat_ok = valid & np.isfinite(tau) & (tau > 0.1) & (tau < 1.0)
        lat_stat = np.where(lat_ok, lat_stat, -np.inf)

        i_b = int(np.argmax(bias_stat))
        if np.isfinite(bias_stat[i_b]):
            tail = slice(i_b, None)
            b = np.nanmean(nu[tail], axis=0)
            scale = 1.0
            if code != 0:  # range: thử mô hình nhân (range × scale) nếu khớp hơn mô hình cộng
                zr = np.asarray(r["z_hat"], dtype=float)[tail, 0]
                nr = nu[tail, 0]
                k = np.sum(nr * zr) / max(np.sum(zr * zr), 1e-9)
                if np.sum((nr - k * zr) ** 2) < np.sum((nr - b[0]) ** 2):
                    scale, b[0] = 1.0 + k, 0.0
            cands.append({"sensor": names[code], "type": "bias", "code": code,
                          "onset": float(t[i_b]), "score": float(bias_stat[i_b] / GLR_BIAS_THR),
                          "estimate": {"bias": np.pad(b, (0, 3 - m)), "scale": float(scale)}})

        i_l = int(np.argmax(lat_stat))
        if np.isfinite(lat_stat[i_l]):
            cands.append({"sensor": names[code], "type": "latency", "code": code,
                          "onset": float(t[i_l]), "score": float(lat_stat[i_l] / GLR_LAT_THR),
                          "estimate": float(tau[i_l])})

    cands = sorted((c for c in cands if c["score"] > 1.0), key=lambda c: -c["score"])
    if not cands:
        return {"sensor": None, "type": None, "onset": None, "score": 0, "code": None,
                "estimate": None, "candidates": []}
    return {**cands[0], "candidates": cands}
    # END TODO 8


# =============================================================================== BONUS
def ci_fuse(xa, Pa, xb, Pb, n_grid: int = 101):
    """Covariance intersection (B1): hợp nhất hai ước lượng có tương quan chưa biết.

    ``P⁻¹ = ω Pa⁻¹ + (1 − ω) Pb⁻¹``, ``x = P (ω Pa⁻¹ xa + (1 − ω) Pb⁻¹ xb)``, chọn ``ω ∈ [0, 1]`` cực tiểu
    ``trace(P)`` (lưới ``n_grid`` điểm).

    Returns:
        ``(x, P, omega)``.
    """
    # BEGIN BONUS
    xa, xb = np.asarray(xa, float), np.asarray(xb, float)
    Ia, Ib = np.linalg.inv(Pa), np.linalg.inv(Pb)
    best = None
    for w in np.linspace(0.0, 1.0, n_grid):
        P = np.linalg.inv(w * Ia + (1.0 - w) * Ib)
        P = (P + P.T) / 2
        tr = float(np.trace(P))
        if best is None or tr < best[0]:
            best = (tr, w, P)
    _, w, P = best
    x = P @ (w * Ia @ xa + (1.0 - w) * Ib @ xb)
    return x, P, float(w)
    # END BONUS


def oosm_reprocess(history: list, scan: tuple):
    """Xử lý phép đo đến muộn (B2) bằng cách sắp xếp lại và chạy lại.

    Args:
        history: List các mục ``(t, sensor, z, ego, snapshot)`` đã xử lý, tăng dần theo ``t``;
            ``snapshot`` là bản sao tracker NGAY TRƯỚC khi xử lý mục đó.
        scan: ``(t, sensor, z, ego)`` của phép đo đến muộn (``t`` nhỏ hơn thời điểm hiện tại của tracker).

    Returns:
        ``(tracker, new_history)``: tracker sau khi đã chạy lại từ snapshot trước ``t`` với ``scan`` chèn
        đúng thứ tự, và lịch sử mới (snapshot được tạo lại cho các mục đã chạy lại). Dùng
        ``copy.deepcopy`` để sao tracker; mỗi mục chạy bằng ``tracker.predict(t)`` rồi
        ``tracker.update(sensor, t, z, ego)``.
    """
    # BEGIN BONUS
    t_new, sensor, z, ego = scan
    if not history or t_new >= history[-1][0]:
        raise ValueError("Phép đo không đến muộn: xử lý bình thường bằng predict/update")
    # vị trí chèn: sau mọi mục có cùng time stamp (giữ thứ tự ổn định)
    k = next(i for i, h in enumerate(history) if h[0] > t_new)
    tracker = copy.deepcopy(history[k][4])  # trạng thái ngay trước mục k
    new_history = list(history[:k])
    for t, s, zz, eg in [(t_new, sensor, z, ego)] + [h[:4] for h in history[k:]]:
        new_history.append((t, s, zz, eg, copy.deepcopy(tracker)))
        tracker.predict(t)
        tracker.update(s, t, zz, eg)
    return tracker, new_history
    # END BONUS


def cusum(s, nu: float = 1.5, h: float = 4.5):
    """CUSUM một phía (B3): ``g_k = max(0, g_{k-1} + s_k − nu)``, báo động khi ``g_k > h``.

    Args:
        s: Chuỗi thống kê (ví dụ NIS/dof theo thời gian).
        nu: Độ trôi cho phép (lớn hơn trung bình lúc bình thường, ≈ 1).
        h: Ngưỡng báo động (≈ 4–5).

    Returns:
        ``(g (n,), alarm_index)``; ``alarm_index`` là ``None`` nếu không báo động.
    """
    # BEGIN BONUS
    s = np.asarray(s, dtype=float)
    g = np.zeros(len(s))
    alarm, acc = None, 0.0
    for k, v in enumerate(s):
        acc = max(0.0, acc + v - nu)
        g[k] = acc
        if alarm is None and acc > h:
            alarm = k
    return g, alarm
    # END BONUS
