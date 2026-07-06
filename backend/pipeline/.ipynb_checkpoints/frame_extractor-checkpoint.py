import cv2
import os
from utils.logger import logger
from config import FRAME_RATE

## extract video frames
def extract_frames(video_path: str, output_dir: str = None) -> list:

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    ## calculate fps*sec !

    fps = cap.get(cv2.CAP_PROP_FPS) or FRAME_RATE
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    logger.info(f"Processing Video: {video_path} | Native FPS={fps:.1f} | Frame Count={total}")

    frames = []
    idx = 0
    ## Reading frame one by one 
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            cv2.imwrite(os.path.join(output_dir, f"frame_{idx:04d}.png"), frame)
        frames.append(frame)
        idx += 1

    ## Release the video capture object
    cap.release()
    logger.info(f"Successfully extracted {len(frames)} frames.")
    return frames