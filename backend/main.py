from pipeline.video_processor import process_video_to_roi
from config import ROI_DIR
import numpy as np

# Run the complete nail pallor pipeline
result = process_video_to_roi(
    video_path="dataset/video/patient_01.mp4",
    output_roi_dir=ROI_DIR
)

rois = result["rois"]
pcc_list = result["pcc_list"]
critical_points = result["critical_points"]

print("\n" + "="*50)
print("              NAIL PALLOR PIPELINE OUTPUT")
print("="*50)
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
    
    # Calculate Primary Features as per Section 3.4.1 (Algorithm 4)
    deox_time = (P2 - P1) / 30.0
    reox_time = (P4 - P3) / 30.0
    time_ratio = deox_time / reox_time if reox_time != 0 else 0.0
    
    deox_slope = (pcc_list[P2] - pcc_list[P1]) / (P2 - P1) if P2 != P1 else 0.0
    reox_slope = (pcc_list[P4] - pcc_list[P3]) / (P4 - P3) if P4 != P3 else 0.0
    slope_ratio = deox_slope / reox_slope if reox_slope != 0 else 0.0
    
    print("\n--- Extracted Timing & Slope Features ---")
    print(f"Deoxygenation Time: {deox_time:.2f}s")
    print(f"Reoxygenation Time: {reox_time:.2f}s")
    print(f"Time Ratio (Deox/Reox): {time_ratio:.4f}")
    print(f"Deoxygenation Slope:    {deox_slope:.6f} delta-PCC/frame")
    print(f"Reoxygenation Slope:    {reox_slope:.6f} delta-PCC/frame")
    print(f"Slope Ratio (Deox/Reox): {slope_ratio:.4f}")
else:
    print("\nWarning: Could not detect all 4 critical points.")
print("="*50 + "\n")