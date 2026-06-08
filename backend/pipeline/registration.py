import cv2
import numpy as np
from utils.logger import logger

def register_frames(frames: list) -> list:

    if not frames:
        return []

    # Choose first frame as reference
    ref_frame = frames[0]
    ref_gray = cv2.cvtColor(ref_frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    
    # Define downscaling configuration for faster, more stable registration
    scale_factor = 0.25
    ref_gray_small = cv2.resize(ref_gray, (0, 0), fx=scale_factor, fy=scale_factor)
    
    registered = [ref_frame.copy()]
    
    # Configure ECC: reduced iterations and looser epsilon for faster convergence
    warp_mode = cv2.MOTION_TRANSLATION
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-3)

    for i, frame in enumerate(frames[1:], start=1):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray_small = cv2.resize(gray, (0, 0), fx=scale_factor, fy=scale_factor)
        
        # ECC initialization
        warp_matrix_small = np.eye(2, 3, dtype=np.float32)
        try:
            # ECC maximization on downscaled images
            _, warp_small = cv2.findTransformECC(
                ref_gray_small, gray_small, warp_matrix_small,
                warp_mode, criteria
            )
            # Warp matrix is for the downscaled frame. 
            # We scale the translation terms (tx and ty in the third column) back to full resolution.
            warp = warp_small.copy()
            warp[0, 2] /= scale_factor
            warp[1, 2] /= scale_factor
            
            # Warp the original image to align it with the reference frame
            aligned = cv2.warpAffine(
                frame, warp,
                (frame.shape[1], frame.shape[0]),
                flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
            )
        except cv2.error:
            # ECC failure: fall back to keeping the original frame
            aligned = frame.copy()
            logger.warning(f"ECC registration failed for frame {i}. Using unaligned frame.")
        
        registered.append(aligned)

    logger.info(f"Image registration completed for {len(registered)} frames.")
    return registered

