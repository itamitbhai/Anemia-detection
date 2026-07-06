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

    ## Detect P1, P2, P3, P4 from PCC signal dynamically using signal-driven extrema.
    
    ## P1 = first significant minima (Deoxygenation Start)
    ## P2 = first significant maxima after P1 (Deoxygenation End / Hold Start)
    ## P3 = first significant minima after P2 (Release Point / Recovery Start)
    ## P4 = first significant maxima after P3 (Reoxygenation End)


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


def extract_features(rois, pcc_list, critical_points, fps=30, age=30.0, gender=1):
    """
    Extracts the 98 features defined in Section 3.4.1 of the paper:
    - 6 timing & slope features (Deox time, Reox time, Time ratio, Deox slope, Reox slope, Slope ratio)
    - 10 features for FR1 (mean red intensities of first 10 frames)
    - 80 features for FR2-FR5 (10 backward and 10 forward frames' mean red intensities from P1, P2, P3, P4)
    - 2 demographic features (Age, Gender)
    
    Parameters:
    -----------
    rois : list of np.ndarray
        List of ROI frames (BGR format).
    pcc_list : list of float
        List of Pearson Correlation Coefficients computed for each frame.
    critical_points : dict or list or tuple
        The 4 critical points. Can be a dict like {"P1": p1, ...} or list/tuple of length 4.
    fps : float, optional
        Frame rate of the video. Default is 30.
    age : float, optional
        Age of the subject. Default is 30.0.
    gender : int, optional
        Gender of the subject (0 for male, 1 for female). Default is 1.
        
    Returns:
    --------
    dict:
        A dictionary containing:
        - "features": dict of named feature lists/values.
        - "feature_vector": flat 1D numpy array of size 98.
    """
    # 1. Parse critical points
    if isinstance(critical_points, dict):
        P1 = int(critical_points["P1"])
        P2 = int(critical_points["P2"])
        P3 = int(critical_points["P3"])
        P4 = int(critical_points["P4"])
    else:
        P1, P2, P3, P4 = [int(p) for p in critical_points]
        
    num_frames = len(rois)
    if num_frames == 0:
        raise ValueError("rois list cannot be empty")
        
    # 2. Timing and Slope Features
    deox_time = (P2 - P1) / float(fps)
    reox_time = (P4 - P3) / float(fps)
    time_ratio = deox_time / reox_time if reox_time != 0.0 else 0.0
    
    deox_slope = (pcc_list[P2] - pcc_list[P1]) / float(P2 - P1) if P2 != P1 else 0.0
    reox_slope = (pcc_list[P4] - pcc_list[P3]) / float(P4 - P3) if P4 != P3 else 0.0
    slope_ratio = deox_slope / reox_slope if reox_slope != 0.0 else 0.0
    
    # 3. Helper to get mean red intensity of an ROI
    def get_mean_red(roi):
        if roi is None:
            return 0.0
        if len(roi.shape) == 3:
            return float(np.mean(roi[:, :, 2])) # Red channel in BGR
        else:
            return float(np.mean(roi))
            
    # 4. FR1: Mean red intensity of first 10 frames
    fr1 = []
    for idx in range(10):
        # Clamp to bounds if video is too short
        clamped_idx = max(0, min(idx, num_frames - 1))
        fr1.append(get_mean_red(rois[clamped_idx]))
        
    # 5. FR2 - FR5: 10 frames backward and 10 frames forward from P1, P2, P3, P4
    def get_neighborhood_features(P):
        vals = []
        # 10 frames backward: P-10 to P-1
        for offset in range(-10, 0):
            clamped_idx = max(0, min(P + offset, num_frames - 1))
            vals.append(get_mean_red(rois[clamped_idx]))
        # 10 frames forward: P+1 to P+10
        for offset in range(1, 11):
            clamped_idx = max(0, min(P + offset, num_frames - 1))
            vals.append(get_mean_red(rois[clamped_idx]))
        return vals

    fr2 = get_neighborhood_features(P1)
    fr3 = get_neighborhood_features(P2)
    fr4 = get_neighborhood_features(P3)
    fr5 = get_neighborhood_features(P4)
    
    # 6. Demographics
    demographics = [float(age), float(gender)]
    
    # 7. Assemble final feature vector
    # Ordered exactly as: [deox_time, reox_time, time_ratio, deox_slope, reox_slope, slope_ratio, FR1 (10), FR2 (20), FR3 (20), FR4 (20), FR5 (20), Age, Gender]
    feature_vector = np.concatenate([
        [deox_time, reox_time, time_ratio, deox_slope, reox_slope, slope_ratio],
        fr1,
        fr2,
        fr3,
        fr4,
        fr5,
        demographics
    ]).astype(np.float32)
    
    return {
        "features": {
            "deox_time": deox_time,
            "reox_time": reox_time,
            "time_ratio": time_ratio,
            "deox_slope": deox_slope,
            "reox_slope": reox_slope,
            "slope_ratio": slope_ratio,
            "fr1": fr1,
            "fr2": fr2,
            "fr3": fr3,
            "fr4": fr4,
            "fr5": fr5,
            "age": age,
            "gender": gender
        },
        "feature_vector": feature_vector
    }