import numpy as np
from scipy.signal import savgol_filter, find_peaks
from scipy.interpolate import UnivariateSpline


def compute_red_histogram(roi):
    # Only compute histogram for pixels that are not black (background)
    # roi is in BGR format, so red channel is roi[:, :, 2]
    # We find pixels where at least one channel is non-zero
    mask = np.any(roi > 0, axis=-1)
    red_pixels = roi[:, :, 2][mask]
    
    if len(red_pixels) == 0:
        return np.zeros(256, dtype=np.float32)
        
    hist, _ = np.histogram(red_pixels, bins=256, range=(0, 256))
    
    # Normalize the histogram
    hist_sum = np.sum(hist)
    if hist_sum > 0:
        hist = hist.astype(np.float32) / hist_sum
    return hist


def pearson_correlation(hist1, hist2):
    # Calculate Pearson Correlation Coefficient (PCC) between two normalized histograms
    if np.std(hist1) == 0 or np.std(hist2) == 0:
        return 0.0
    corr = np.corrcoef(hist1, hist2)[0, 1]
    if np.isnan(corr):
        return 0.0
    return float(corr)


def estimate_critical_points(
    pcc_list,
    fps=30,
    **kwargs
):
    """
    Detect P1, P2, P3, P4 from PCC signal dynamically using signal-driven extrema.
    
    P1 = first significant minima (Deoxygenation Start)
    P2 = first significant maxima after P1 (Deoxygenation End / Hold Start)
    P3 = first significant minima after P2 (Release Point / Recovery Start)
    P4 = first significant maxima after P3 (Reoxygenation End)
    """

    pcc = np.asarray(pcc_list, dtype=np.float32)
    n = len(pcc)

    if n < 40:
        raise ValueError("Signal too short")

    # ==================================================
    # B-Spline smoothing
    # ==================================================
    x = np.arange(n)
    spline = UnivariateSpline(x, pcc, s=0.5)
    spline_pcc = spline(x)

    # ==================================================
    # Savitzky-Golay smoothing
    # ==================================================
    # Window size must be odd, less than or equal to n, and greater than polyorder (3)
    window_len = 15
    if window_len >= n:
        window_len = n - 1 if n % 2 == 0 else n
    window_len = max(5, window_len)
    
    smooth_pcc = savgol_filter(
        spline_pcc,
        window_length=window_len,
        polyorder=3
    )

    # ==================================================
    # Gradient calculation & smoothing
    # ==================================================
    grad = np.gradient(smooth_pcc)
    smooth_grad = savgol_filter(
        grad,
        window_length=window_len,
        polyorder=3
    )

    # ==================================================
    # Significant peaks detection in gradient
    # ==================================================
    prominence = 0.03 * np.max(np.abs(smooth_grad)) if np.max(np.abs(smooth_grad)) > 0 else 0.01

    maxima, _ = find_peaks(smooth_grad, prominence=prominence)
    minima, _ = find_peaks(-smooth_grad, prominence=prominence)

    maxima = list(maxima)
    minima = list(minima)

    # Fallback to any peaks if prominence is too high/low
    if not minima:
        minima, _ = find_peaks(-smooth_grad)
        minima = list(minima)
    if not maxima:
        maxima, _ = find_peaks(smooth_grad)
        maxima = list(maxima)

    # Hard numpy fallback for local extrema
    if not minima:
        minima = list(np.where((smooth_grad[1:-1] < smooth_grad[:-2]) & (smooth_grad[1:-1] < smooth_grad[2:]))[0] + 1)
    if not maxima:
        maxima = list(np.where((smooth_grad[1:-1] > smooth_grad[:-2]) & (smooth_grad[1:-1] > smooth_grad[2:]))[0] + 1)

    minima.sort()
    maxima.sort()

    # ==================================================
    # P1: Deoxygenation Start
    # ==================================================
    # The first local minimum (steepest descent)
    # Exclude initial noise frames (first 5 frames)
    p1_candidates = [m for m in minima if m >= 5]
    if p1_candidates:
        P1 = p1_candidates[0]
    elif minima:
        P1 = minima[0]
    else:
        P1 = int(np.argmin(smooth_grad))

    # ==================================================
    # P2: Deoxygenation Stop
    # ==================================================
    # First maximum of gradient after P1
    p2_candidates = [m for m in maxima if m > P1]
    if p2_candidates:
        P2 = p2_candidates[0]
    else:
        remaining_range = smooth_grad[P1+1:]
        if len(remaining_range) > 0:
            P2 = int(np.argmax(remaining_range) + P1 + 1)
        else:
            P2 = P1 + 1

    # ==================================================
    # P3: Release Event / Recovery Start
    # ==================================================
    # First minimum of gradient after P2
    p3_candidates = [m for m in minima if m > P2]
    if p3_candidates:
        P3 = p3_candidates[0]
    else:
        remaining_range = smooth_grad[P2+1:]
        if len(remaining_range) > 0:
            P3 = int(np.argmin(remaining_range) + P2 + 1)
        else:
            P3 = P2 + 1

    # ==================================================
    # P4: Reoxygenation End
    # ==================================================
    # First maximum of gradient after P3
    p4_candidates = [m for m in maxima if m > P3]
    if p4_candidates:
        P4 = p4_candidates[0]
    else:
        remaining_range = smooth_grad[P3+1:]
        if len(remaining_range) > 0:
            P4 = int(np.argmax(remaining_range) + P3 + 1)
        else:
            P4 = P3 + 1

    # ==================================================
    # Physiological correction & ordering checks
    # ==================================================
    P1 = int(P1)
    P2 = int(P2)
    P3 = int(P3)
    P4 = int(P4)

    if P2 <= P1:
        P2 = P1 + 1

    if P3 <= P2:
        P3 = P2 + 1

    if P4 <= P3:
        P4 = P3 + 1

    # Clamp bounds to make sure indices stay in valid range
    P1 = min(max(0, P1), n - 4)
    P2 = min(max(P1 + 1, P2), n - 3)
    P3 = min(max(P2 + 1, P3), n - 2)
    P4 = min(max(P3 + 1, P4), n - 1)

    # ==================================================
    # Confidence calculation
    # ==================================================
    max_grad = np.max(np.abs(smooth_grad))
    if max_grad == 0:
        max_grad = 1.0

    confidence = {
        "P1": round(float(abs(smooth_grad[P1]) / max_grad), 3),
        "P2": round(float(abs(smooth_grad[P2]) / max_grad), 3),
        "P3": round(float(abs(smooth_grad[P3]) / max_grad), 3),
        "P4": round(float(abs(smooth_grad[P4]) / max_grad), 3)
    }

    return {
        "P1": P1,
        "P2": P2,
        "P3": P3,
        "P4": P4,
        "confidence": confidence,
        "smooth_pcc": smooth_pcc,
        "gradient": smooth_grad
    }