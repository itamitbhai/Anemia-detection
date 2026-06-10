import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Video & Frame Settings 
VIDEO_DURATION_SEC   = 30       # total video recording duration in seconds
FRAME_RATE           = 30       # frame rate (fps) -> 900 frames total
TOTAL_FRAMES         = VIDEO_DURATION_SEC * FRAME_RATE  # 900 frames
PRESSURE_START_SEC   = 7        # pressure applied at 7s
PRESSURE_HOLD_SEC    = 14       # pressure maintained for 14s

# ROI Selection Dimensions 
ROI_WIDTH            = 300     
ROI_HEIGHT           = 280      

# ISO 19264 Quality Assessment Thresholds 
IQ_DYNAMIC_RANGE_MIN = 1.9   
IQ_NOISE_MAX         = 6.0
IQ_SHARPNESS_MAX     = 1.2

# Directory Paths 
DATASET_DIR       = os.path.join(BASE_DIR, "dataset")
FRAMES_DIR        = os.path.join(DATASET_DIR, "frames")
ROI_DIR           = os.path.join(DATASET_DIR, "roi")
INPUT_IMAGES_DIR  = os.path.join(DATASET_DIR, "input_images")
OUTPUT_ROI_DIR    = os.path.join(DATASET_DIR, "output_roi")

# Ensure required folders
for folder in [DATASET_DIR, FRAMES_DIR, ROI_DIR, INPUT_IMAGES_DIR, OUTPUT_ROI_DIR]:
    os.makedirs(folder, exist_ok=True)
