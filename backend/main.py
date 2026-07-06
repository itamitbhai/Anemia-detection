import os
import argparse
from pipeline.video_processor import process_video_to_roi
from config import ROI_DIR, DATASET_DIR

def main():
    parser = argparse.ArgumentParser(description="Nail Pallor Anemia Analysis Pipeline")
    parser.add_argument(
        "--video",
        type=str,
        help="Path to the video file or just the video filename inside dataset/video."
    )
    args = parser.parse_args()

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
        output_roi_dir=ROI_DIR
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

if __name__ == "__main__":
    main()