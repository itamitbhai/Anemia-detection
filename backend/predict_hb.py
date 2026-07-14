import argparse
import os

from pipeline.video_processor import process_video_to_roi
from models.fusion1 import Fusion1Model
from config import BASE_DIR
from utils.logger import logger
from utils.input_helpers import prompt_age_gender

DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "saved_models", "fusion1.joblib")


def main():
    parser = argparse.ArgumentParser(description="Predict haemoglobin level from a nail-pallor video using Fusion-1.")
    parser.add_argument("--video", required=True, help="Path to the nail-pallor video.")
    parser.add_argument("--age", type=float, default=None, help="Subject age in years. Prompted if omitted.")
    parser.add_argument("--gender", type=int, default=None, choices=[0, 1], help="0 = male, 1 = female. Prompted if omitted.")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Path to a trained Fusion-1 model.")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        raise FileNotFoundError(
            f"No trained model at {args.model}. Run build_dataset.py + train_fusion1.py first."
        )

    age, gender = prompt_age_gender(args.age, args.gender)
    result = process_video_to_roi(video_path=args.video, age=age, gender=gender)
    features_dict = result.get("features")
    if features_dict is None:
        raise RuntimeError("Feature extraction failed for this video (no critical points found).")

    feature_vector = features_dict["feature_vector"]
    model = Fusion1Model.load(args.model)
    predicted_hb = model.predict(feature_vector)[0]

    logger.info(f"Predicted haemoglobin level: {predicted_hb:.2f} g/dL")
    print(f"Predicted Hb: {predicted_hb:.2f} g/dL")


if __name__ == "__main__":
    main()
