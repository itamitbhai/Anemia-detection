import os
import cv2
from pipeline.frame_extractor import extract_frames
from pipeline.quality_assessor import enhance_frame
from pipeline.registration import register_frames
from pipeline.roi_cropper import select_roi_batch
from pipeline.pcc_analyzer import compute_red_histogram, pearson_correlation, estimate_critical_points, extract_features
from config import PRESSURE_START_SEC, PRESSURE_HOLD_SEC, FRAME_RATE
from utils.logger import logger

def process_video_to_roi(video_path: str, output_roi_dir: str = None, age: float = 30.0, gender: int = 1) -> dict:

    logger.info("Initializing nail pallor analysis pipeline...")

    # Frame Extraction
    raw_frames = extract_frames(video_path)
    if not raw_frames:
        logger.error("No frames were extracted. Aborting pipeline.")
        return {"rois": [], "pcc_list": [], "critical_points": [], "features": None}

    # ISO Quality Assessment & Enhancement
    logger.info("Performing quality checks and selective enhancements...")
    enhanced_frames = []
    for idx, frame in enumerate(raw_frames):
        enhanced = enhance_frame(frame)
        enhanced_frames.append(enhanced)

    # Image Registration
    logger.info("Aligning frames via ECC Maximization...")
    registered_frames = register_frames(enhanced_frames)

    # ROI Selection & Cropping
    logger.info("Cropping nail-bed ROI (300x280)...")
    rois = select_roi_batch(registered_frames)

    # Save cropped ROI frames to disk
    if output_roi_dir and rois:
        os.makedirs(output_roi_dir, exist_ok=True)
        logger.info(f"Saving {len(rois)} cropped ROI frames to {output_roi_dir}...")
        for idx, roi in enumerate(rois):
            roi_filename = os.path.join(output_roi_dir, f"roi_{idx:04d}.png")
            cv2.imwrite(roi_filename, roi)

    # PCC Calculation
    logger.info("Calculating Pearson Correlation Coefficients (PCC) for nail-bed regions...")
    pcc_list = []
    if rois:
        ref_hist = compute_red_histogram(rois[0])
        for idx, roi in enumerate(rois):
            hist = compute_red_histogram(roi)
            pcc = pearson_correlation(ref_hist, hist)
            pcc_list.append(pcc)
    else:
        logger.warning("No ROI frames available to calculate PCC.")
        
    # Critical Point Estimation
    critical_points = []
    features_dict = None
    if pcc_list:
        fps_actual = float(FRAME_RATE)
        logger.info("Performing purely signal-driven critical point estimation...")
        points_dict = estimate_critical_points(
            pcc_list,
            fps=fps_actual
        )
        critical_points = [points_dict["P1"], points_dict["P2"], points_dict["P3"], points_dict["P4"]]
        
        # Feature Extraction
        logger.info("Extracting the 98 features as per Section 3.4.1...")
        features_dict = extract_features(
            rois=rois,
            pcc_list=pcc_list,
            critical_points=critical_points,
            fps=fps_actual,
            age=age,
            gender=gender
        )

    logger.info("Pipeline executed successfully!")
    return {
        "rois": rois,
        "pcc_list": pcc_list,
        "critical_points": critical_points,
        "features": features_dict
    }
