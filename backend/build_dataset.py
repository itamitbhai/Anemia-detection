import os
import argparse
import pandas as pd

from pipeline.video_processor import process_video_to_roi
from config import DATASET_DIR
from utils.logger import logger

# Column order must match the concatenation order in
# pipeline.pcc_analyzer.extract_features's "feature_vector".
FEATURE_COLUMNS = (
    ["deox_time", "reox_time", "time_ratio", "deox_slope", "reox_slope", "slope_ratio"]
    + [f"fr1_{i}" for i in range(10)]
    + [f"fr2_{i}" for i in range(20)]
    + [f"fr3_{i}" for i in range(20)]
    + [f"fr4_{i}" for i in range(20)]
    + [f"fr5_{i}" for i in range(20)]
    + ["age", "gender"]
)


def build_row(video_path: str, age: float, gender: int):
    result = process_video_to_roi(video_path=video_path, age=age, gender=gender)
    features_dict = result.get("features")
    if features_dict is None:
        logger.error(f"Feature extraction failed for {video_path} (no critical points found)")
        return None

    feature_vector = features_dict["feature_vector"]
    if len(feature_vector) != len(FEATURE_COLUMNS):
        logger.error(
            f"Unexpected feature vector length for {video_path}: "
            f"got {len(feature_vector)}, expected {len(FEATURE_COLUMNS)}"
        )
        return None

    return list(feature_vector)


def main():
    parser = argparse.ArgumentParser(
        description="Build a Fusion-1 training CSV from a labelled set of nail-pallor videos."
    )
    parser.add_argument(
        "--labels-csv",
        required=True,
        help="CSV with columns: video, age, gender, hb. "
        "'video' is a filename inside --video-dir or an absolute path; "
        "gender is 0=male, 1=female; hb is the clinically measured haemoglobin level (g/dL).",
    )
    parser.add_argument(
        "--video-dir",
        default=os.path.join(DATASET_DIR, "video"),
        help="Directory containing the videos referenced by --labels-csv.",
    )
    parser.add_argument(
        "--output-csv",
        default=os.path.join(DATASET_DIR, "features.csv"),
        help="Where to write the extracted feature dataset.",
    )
    args = parser.parse_args()

    labels_df = pd.read_csv(args.labels_csv)
    required_cols = {"video", "age", "gender", "hb"}
    missing = required_cols - set(labels_df.columns)
    if missing:
        raise ValueError(f"--labels-csv is missing required columns: {sorted(missing)}")

    rows = []
    for _, row in labels_df.iterrows():
        video_ref = str(row["video"])
        video_path = video_ref if os.path.isabs(video_ref) else os.path.join(args.video_dir, video_ref)
        if not os.path.exists(video_path):
            logger.warning(f"Skipping missing video: {video_path}")
            continue

        logger.info(f"Extracting features from {video_path}...")
        feature_values = build_row(video_path, age=row["age"], gender=row["gender"])
        if feature_values is None:
            continue

        rows.append(feature_values + [row["hb"], video_ref])

    if not rows:
        raise RuntimeError("No videos were successfully processed; nothing to write.")

    out_df = pd.DataFrame(rows, columns=FEATURE_COLUMNS + ["hb", "video"])
    out_df.to_csv(args.output_csv, index=False)
    logger.info(f"Wrote {len(out_df)} samples to {args.output_csv}")


if __name__ == "__main__":
    main()
