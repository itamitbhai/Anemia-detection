import os
import sys
import argparse
import cv2
import numpy as np

from pipeline.video_processor import process_video_to_roi
from pipeline.quality_assessor import assess_quality, enhance_frame
from pipeline.roi_cropper import select_roi_single, crop_roi_with_parameters
from config import ROI_DIR, DATASET_DIR, INPUT_IMAGES_DIR, OUTPUT_ROI_DIR, ROI_WIDTH, ROI_HEIGHT
from utils.input_helpers import prompt_age_gender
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


def run_video(args):
    age, gender = prompt_age_gender(args.age, args.gender)

    video_dir = os.path.join(DATASET_DIR, "video")

    if args.video:
        if os.path.exists(args.video):
            video_path = args.video
        else:
            video_path = os.path.join(video_dir, args.video)
    else:
        # Auto-detect videos in dataset/video folder
        valid_extensions = (".mp4", ".avi", ".mov", ".mkv")
        if os.path.exists(video_dir):
            videos = [f for f in os.listdir(video_dir) if f.lower().endswith(valid_extensions)]
        else:
            videos = []

        if not videos:
            video_path = os.path.join(video_dir, "patient_01.mp4")
            print(f"No videos found in {video_dir}. Defaulting to: {video_path}")
        else:
            print(f"Found {len(videos)} video(s) in {video_dir}: {videos}")
            video_path = os.path.join(video_dir, videos[0])
            print(f"Processing: {video_path}")

    if not os.path.exists(video_path):
        print(f"Error: Video file does not exist at {video_path}")
        return

    # Run the complete nail pallor pipeline
    result = process_video_to_roi(
        video_path=video_path,
        output_roi_dir=ROI_DIR,
        age=age,
        gender=gender
    )

    rois = result["rois"]
    pcc_list = result["pcc_list"]
    critical_points = result["critical_points"]
    features_data = result.get("features")

    print("\n" + "="*50)
    print("              NAIL PALLOR PIPELINE OUTPUT")
    print("="*50)
    print(f"Video Processed:            {os.path.basename(video_path)}")
    print(f"Total ROI Frames Processed: {len(rois)}")
    print(f"Total PCC values computed:  {len(pcc_list)}")

    if len(critical_points) == 4:
        P1, P2, P3, P4 = critical_points

        # Calculate timestamps (at 30 fps)
        t1, t2, t3, t4 = P1 / 30.0, P2 / 30.0, P3 / 30.0, P4 / 30.0

        print("\n--- Detected Critical Points ---")
        print(f"P1 (Deoxygenation Start): Frame {P1:03d} | Time: {t1:.2f}s")
        print(f"P2 (Deoxygenation Stop) : Frame {P2:03d} | Time: {t2:.2f}s")
        print(f"P3 (Reoxygenation Start): Frame {P3:03d} | Time: {t3:.2f}s")
        print(f"P4 (Reoxygenation Stop) : Frame {P4:03d} | Time: {t4:.2f}s")

    if features_data is not None:
        features = features_data["features"]
        feature_vector = features_data["feature_vector"]

        print("\n--- Extracted Timing & Slope Features ---")
        print(f"Deoxygenation Time: {features['deox_time']:.2f}s")
        print(f"Reoxygenation Time: {features['reox_time']:.2f}s")
        print(f"Time Ratio (Deox/Reox): {features['time_ratio']:.4f}")
        print(f"Deoxygenation Slope:    {features['deox_slope']:.6f} delta-PCC/frame")
        print(f"Reoxygenation Slope:    {features['reox_slope']:.6f} delta-PCC/frame")
        print(f"Slope Ratio (Deox/Reox): {features['slope_ratio']:.4f}")

        print("\n--- Demographic Features ---")
        print(f"Age: {features['age']:.1f}")
        print(f"Gender: {'Female' if features['gender'] == 1 else 'Male'}")

        print("\n--- Color Intensity Features ---")
        print(f"FR1 (First 10 frames mean red): {[round(x, 2) for x in features['fr1']]}")
        print(f"FR2 (P1 backward/forward mean red - first 5): {[round(x, 2) for x in features['fr2'][:5]]}...")
        print(f"FR3 (P2 backward/forward mean red - first 5): {[round(x, 2) for x in features['fr3'][:5]]}...")
        print(f"FR4 (P3 backward/forward mean red - first 5): {[round(x, 2) for x in features['fr4'][:5]]}...")
        print(f"FR5 (P4 backward/forward mean red - first 5): {[round(x, 2) for x in features['fr5'][:5]]}...")

        print("\n--- Feature Vector ---")
        print(f"Vector Shape: {feature_vector.shape}")
        print(f"First 10 elements: {[round(float(x), 4) for x in feature_vector[:10]]}")
    else:
        print("\nWarning: Could not extract features.")
    print("="*50 + "\n")


def run_image(args):
    if args.input:
        if not args.output:
            print("Error: --output is required when --input is specified.")
            sys.exit(1)
        success = process_single_image(args.input, args.output, args.save_mask)
        if not success:
            sys.exit(1)
    else:
        logger.info(f"Scanning for images in default input directory: {INPUT_IMAGES_DIR}")
        valid_extensions = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")
        image_files = [f for f in os.listdir(INPUT_IMAGES_DIR) if f.lower().endswith(valid_extensions)]

        if not image_files:
            logger.info(f"No images found in {INPUT_IMAGES_DIR}. Please place your input images there.")
            logger.info(f"Example run: Place your finger image in '{INPUT_IMAGES_DIR}' and run: python main.py image")
        else:
            logger.info(f"Found {len(image_files)} image(s) to process.")
            for filename in image_files:
                input_file_path = os.path.join(INPUT_IMAGES_DIR, filename)
                output_file_name = f"roi_{filename}"
                output_file_path = os.path.join(OUTPUT_ROI_DIR, output_file_name)

                logger.info(f"Processing image: {filename}")
                process_single_image(input_file_path, output_file_path)
            logger.info(f"Batch processing completed. All cropped outputs are saved in: {OUTPUT_ROI_DIR}")


def main():
    parser = argparse.ArgumentParser(description="Nail Pallor Anemia Analysis Pipeline")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    video_parser = subparsers.add_parser("video", help="Run the full nail-pallor video pipeline (registration -> ROI -> PCC -> critical points -> features).")
    video_parser.add_argument("--video", type=str, help="Path to the video file or just the video filename inside dataset/video.")
    video_parser.add_argument("--age", type=float, default=None, help="Subject age in years. Prompted if omitted.")
    video_parser.add_argument("--gender", type=int, default=None, choices=[0, 1], help="0 = male, 1 = female. Prompted if omitted.")
    video_parser.set_defaults(func=run_video)

    image_parser = subparsers.add_parser("image", help="Crop the ROI from a single finger image, or batch-process dataset/input_images.")
    image_parser.add_argument("--input", help="Path to a single input finger image. If omitted, processes all images in dataset/input_images.")
    image_parser.add_argument("--output", help="Path to save the cropped ROI image (required if --input is used).")
    image_parser.add_argument("--save-mask", help="Optional path to save the skin mask for single image mode.")
    image_parser.set_defaults(func=run_image)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
