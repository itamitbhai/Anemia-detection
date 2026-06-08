import os
import cv2
from pipeline.frame_extractor import extract_frames
from pipeline.quality_assessor import enhance_frame
from pipeline.registration import register_frames
from pipeline.roi_cropper import select_roi_batch
from utils.logger import logger

def process_video_to_roi(video_path: str, output_roi_dir: str = None) -> list:

    logger.info("Initializing nail pallor analysis pipeline (up to ROI)...")

    # Frame Extraction
    raw_frames = extract_frames(video_path)
    if not raw_frames:
        logger.error("No frames were extracted. Aborting pipeline.")
        return []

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

    logger.info("Pipeline executed successfully up to ROI selection!")
    return rois
