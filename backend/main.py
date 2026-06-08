from pipeline.video_processor import process_video_to_roi
from config import ROI_DIR

video_path = "dataset/test.mp4"

rois = process_video_to_roi(
    video_path="dataset/video/patient_01.mp4",
    output_roi_dir=ROI_DIR
)

print(f"Generated {len(rois)} ROI frames")