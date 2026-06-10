import cv2
import numpy as np
from config import IQ_DYNAMIC_RANGE_MIN, IQ_NOISE_MAX, IQ_SHARPNESS_MAX
from utils.logger import logger

## This is the ISO 19264 quality assessment function (table 1)

def calculate_dynamic_range(gray: np.ndarray) -> float:  ## Grayscale image input leta hai
                                                         ## Dynamic Range calculate karta hai.
    mn = max(1, int(gray.min()))
    mx = max(1, int(gray.max()))
    return float(np.log10(mx / mn))

## calculate noise level
def calculate_noise_level(gray: np.ndarray) -> float:
    lap = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F) ## laplacian kernel apply example Smooth image → small Laplacian
## noisy image → large Laplacian

    return float(np.std(lap)) 

## calculate sharpness

def calculate_sharpness(gray: np.ndarray) -> float:
    dx = np.diff(gray.astype(np.float32), axis=1)
    dy = np.diff(gray.astype(np.float32), axis=0)
    var = np.var(dx) + np.var(dy)
    mean = max(1.0, float(np.mean(gray))) ## average pixel intensity
    return float(var / mean) ## sharpness increases with contrast

## apply all metrics to frame
def assess_quality(frame: np.ndarray) -> dict:

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dr = calculate_dynamic_range(gray)
    noise = calculate_noise_level(gray)
    sharp = calculate_sharpness(gray)
    ## condition checks (quality requirements)
    passed = (dr >= IQ_DYNAMIC_RANGE_MIN and
              noise < IQ_NOISE_MAX and
              sharp <= IQ_SHARPNESS_MAX)
    return {
        "dynamic_range": dr,
        "noise": noise,
        "sharpness": sharp,
        "passed": passed   # True/False
    }

def bit_plane_enhance(frame: np.ndarray) -> np.ndarray:
    """
    Enhances the dynamic range of the frame non-destructively using min-max stretching.
    """
    return cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX)

def denoise_frame(frame: np.ndarray) -> np.ndarray: ## noise removal
    return cv2.GaussianBlur(frame, (3, 3), sigmaX=1.0) ## gaussian blur

def enhance_frame(frame: np.ndarray) -> np.ndarray: ## if frame not pass in quality check

    qa = assess_quality(frame)
    if qa["passed"]:
        return frame

    enhanced = frame.copy() ## copy frame
    if qa["dynamic_range"] < IQ_DYNAMIC_RANGE_MIN:
        enhanced = bit_plane_enhance(enhanced)

    enhanced = denoise_frame(enhanced) ## if not pass then noise removal
    logger.debug(f"Frame enhanced due to QA failure: {qa}")
    return enhanced
