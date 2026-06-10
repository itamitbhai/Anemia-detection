import os
import sys
import cv2
import argparse
import numpy as np

# Ensure backend directory is in python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import ROI_WIDTH, ROI_HEIGHT, INPUT_IMAGES_DIR, OUTPUT_ROI_DIR
from pipeline.quality_assessor import assess_quality, enhance_frame
from pipeline.roi_cropper import select_roi_single, crop_roi_with_parameters
from utils.logger import logger

def process_single_image(input_path: str, output_path: str, save_mask_path: str = None) -> bool:
    ## Reads an image, assesses/enhances quality, detects and crops ROI, and saves the result.

    logger.info(f"Loading input image: {input_path}")
    if not os.path.exists(input_path):
        logger.error(f"Input image path does not exist: {input_path}")
        return False

    image = cv2.imread(input_path)
    if image is None:
        logger.error(f"Failed to read image (invalid image file or format): {input_path}")
        return False

    # 1. Quality Assessment
    qa = assess_quality(image)
    logger.info(
        f"Quality Check - Passed: {qa['passed']} | "
        f"Dynamic Range: {qa['dynamic_range']:.2f} | "
        f"Noise: {qa['noise']:.2f} | "
        f"Sharpness: {qa['sharpness']:.2f}"
    )

    # 2. Enhancement
    logger.info("Applying quality enhancements...")
    enhanced = enhance_frame(image)

    # 3. ROI Cropping
    logger.info("Detecting and cropping finger tip ROI...")
    roi_finger_only, skin_mask = select_roi_single(enhanced)

    if roi_finger_only is None:
        logger.warning("Automatic ROI detection failed. Using center crop fallback.")
        # Fallback to center crop
        h, w = enhanced.shape[:2]
        r0 = max(0, (h - ROI_HEIGHT) // 2)
        c0 = max(0, (w - ROI_WIDTH) // 2)
        crop_coords = (c0, c0 + ROI_WIDTH, r0, r0 + ROI_HEIGHT)
        roi_mask = np.ones((ROI_HEIGHT, ROI_WIDTH), dtype=np.uint8) * 255
        roi_finger_only = crop_roi_with_parameters(enhanced, crop_coords, roi_mask)
    else:
        logger.info("Finger tip ROI successfully detected and cropped.")

    # 4. Save output ROI image
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    cv2.imwrite(output_path, roi_finger_only)
    logger.info(f"Cropped ROI image saved successfully to: {output_path}")

    # 5. Save skin mask if path is provided
    if save_mask_path and skin_mask is not None:
        mask_dir = os.path.dirname(save_mask_path)
        if mask_dir:
            os.makedirs(mask_dir, exist_ok=True)
        cv2.imwrite(save_mask_path, skin_mask)
        logger.info(f"Skin mask image saved successfully to: {save_mask_path}")

    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crop the Region of Interest (ROI) from finger images.")
    parser.add_argument("--input", help="Path to a single input finger image. If omitted, will process all images in dataset/input_images.")
    parser.add_argument("--output", help="Path to save the cropped ROI image (required if --input is used).")
    parser.add_argument("--save-mask", help="Optional path to save the skin mask for single image mode.")

    args = parser.parse_args()

    if args.input:
        if not args.output:
            parser.error("--output is required when --input is specified.")
        success = process_single_image(args.input, args.output, args.save_mask)
        if not success:
            sys.exit(1)
    else:
        logger.info(f"Scanning for images in default input directory: {INPUT_IMAGES_DIR}")
        valid_extensions = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")
        image_files = [f for f in os.listdir(INPUT_IMAGES_DIR) if f.lower().endswith(valid_extensions)]
        
        if not image_files:
            logger.info(f"No images found in {INPUT_IMAGES_DIR}. Please place your input images there.")
            logger.info(f"Example run: Place your finger image in '{INPUT_IMAGES_DIR}' and run: python process_image.py")
        else:
            logger.info(f"Found {len(image_files)} image(s) to process.")
            for filename in image_files:
                input_file_path = os.path.join(INPUT_IMAGES_DIR, filename)
                # Name the output as roi_<original_filename>
                output_file_name = f"roi_{filename}"
                output_file_path = os.path.join(OUTPUT_ROI_DIR, output_file_name)
                
                logger.info(f"Processing image: {filename}")
                process_single_image(input_file_path, output_file_path)
            logger.info(f"Batch processing completed. All cropped outputs are saved in: {OUTPUT_ROI_DIR}")
