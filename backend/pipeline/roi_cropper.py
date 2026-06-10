import cv2
import numpy as np
from config import ROI_WIDTH, ROI_HEIGHT
from utils.logger import logger

def _four_extreme_points(contour: np.ndarray):
    pts = contour[:, 0, :]  # shape: (N, 2) where column=x (index 0), row=y (index 1)
    top = pts[pts[:, 1].argmin(), 1]
    bot = pts[pts[:, 1].argmax(), 1]
    left = pts[pts[:, 0].argmin(), 0]
    right = pts[pts[:, 0].argmax(), 0]
    return int(top), int(bot), int(left), int(right)

def select_roi_single(frame: np.ndarray):
    """
    Selects and crops the finger tip ROI for a single frame.
    """
    res = detect_roi_parameters(frame)
    if res[0] is None:
        return None, res[2]
    
    crop_coords, roi_mask, skin_mask = res
    roi_finger_only = crop_roi_with_parameters(frame, crop_coords, roi_mask)
    return roi_finger_only, skin_mask

def select_roi_batch(frames: list) -> list:
    """
    Selects and crops the finger tip ROI for a batch of frames using a reference frame.
    """
    if not frames:
        return []

    crop_coords = None
    roi_mask = None
    ref_idx = -1

    # Try to find a reference frame that successfully detects ROI parameters
    for idx, frame in enumerate(frames):
        coords, mask, _ = detect_roi_parameters(frame)
        if coords is not None and mask is not None:
            crop_coords = coords
            roi_mask = mask
            ref_idx = idx
            logger.info(f"Using frame {idx} as reference for ROI detection parameters.")
            break

    # Fallback if no frames were successful
    if crop_coords is None or roi_mask is None:
        h, w = frames[0].shape[:2]
        r0 = max(0, (h - ROI_HEIGHT) // 2)
        c0 = max(0, (w - ROI_WIDTH) // 2)
        crop_coords = (c0, c0 + ROI_WIDTH, r0, r0 + ROI_HEIGHT)
        roi_mask = np.ones((ROI_HEIGHT, ROI_WIDTH), dtype=np.uint8) * 255
        logger.warning("ROI detection failed for all frames. Using fallback center crop with full mask.")

    # Apply the same crop coordinates and mask to all frames
    rois = []
    for idx, frame in enumerate(frames):
        roi = crop_roi_with_parameters(frame, crop_coords, roi_mask)
        rois.append(roi)

    logger.info(f"ROI Selection complete: Cropped {len(rois)} frames successfully using reference frame {ref_idx}.")
    return rois

def detect_roi_parameters(frame: np.ndarray):
    """
    Detects ROI parameters (crop coordinates and finger mask) dynamically from the frame.
    Uses Y-channel Otsu's thresholding to find the centroid of the transilluminated nail bed.
    """
    h, w = frame.shape[:2]
    
    # Convert to int16 to avoid underflow in subtraction
    frame_cast = frame.astype(np.int16)
    b, g, r = cv2.split(frame_cast)

    # 1. Skin color detection: R > G and R > B with a margin of 4
    color_mask = ((r - g > 4) & (r - b > 4)).astype(np.uint8) * 255

    # Intersect with Otsu's thresholding on the Red channel to filter out dark background glow
    r_uint8 = frame[:, :, 2]
    _, otsu_mask = cv2.threshold(r_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    skin_mask = cv2.bitwise_and(color_mask, otsu_mask)

    # 2. Morphological operations: erosion followed by dilation to clean up mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    eroded = cv2.erode(skin_mask, kernel, iterations=1)
    dilated = cv2.dilate(eroded, kernel, iterations=3)

    # 3. Contour detection
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None, None, skin_mask

    # 4. Filter contours to find the main finger (must be in the center vertically)
    finger_contour = None
    max_area = 0
    for c in contours:
        area = cv2.contourArea(c)
        if area < 3000:
            continue
        x, y, w_box, h_box = cv2.boundingRect(c)
        cy = y + h_box / 2
        # Vertical center of finger must be in the middle 50% of the image
        if cy < 0.25 * h or cy > 0.75 * h:
            continue
        if area > max_area:
            max_area = area
            finger_contour = c

    if finger_contour is None:
        # Fallback to largest contour
        finger_contour = max(contours, key=cv2.contourArea)

    # Create final mask for the finger
    finger_mask = np.zeros_like(skin_mask)
    cv2.drawContours(finger_mask, [finger_contour], -1, 255, -1)
    finger_mask = cv2.dilate(finger_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)

    # Determine finger orientation (horizontal vs vertical)
    pts = finger_contour[:, 0, :]
    leftmost = pts[pts[:, 0].argmin()]
    rightmost = pts[pts[:, 0].argmax()]
    margin = 5
    enters_left = (leftmost[0] <= margin)
    enters_right = (rightmost[0] >= w - 1 - margin)
    is_horizontal = (enters_left != enters_right)

    # 5. Extract Y (luminance) channel to detect the nail center dynamically
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    y_channel = ycrcb[:, :, 0]
    
    # Mask Y channel to only look at the finger region
    y_finger = np.where(finger_mask > 0, y_channel, 0)
    y_pixels = y_channel[finger_mask > 0]
    
    nail_center_x, nail_center_y = None, None
    if len(y_pixels) > 0:
        # Otsu thresholding on the Y channel to separate the bright nail bed from skin
        otsu_val, _ = cv2.threshold(y_pixels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, bright_mask = cv2.threshold(y_finger, otsu_val, 255, cv2.THRESH_BINARY)
        
        # Clean the bright region mask morphologically
        bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_CLOSE, kernel)
        bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_OPEN, kernel)
        
        bright_contours, _ = cv2.findContours(bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if bright_contours:
            # Select the largest bright region inside the finger
            best_bright = max(bright_contours, key=cv2.contourArea)
            M = cv2.moments(best_bright)
            if M["m00"] != 0:
                nail_center_x = int(M["m10"] / M["m00"])
                nail_center_y = int(M["m01"] / M["m00"])

    # Fallback to orientation-based fingertip heuristic if dynamic detection fails
    if nail_center_x is None or nail_center_y is None:
        pts = finger_contour[:, 0, :]
        leftmost = pts[pts[:, 0].argmin()]
        rightmost = pts[pts[:, 0].argmax()]
        topmost = pts[pts[:, 1].argmin()]
        bottommost = pts[pts[:, 1].argmax()]

        margin = 5
        enters_left = (leftmost[0] <= margin)
        enters_right = (rightmost[0] >= w - 1 - margin)
        enters_top = (topmost[1] <= margin)
        enters_bottom = (bottommost[1] >= h - 1 - margin)

        if enters_left and not enters_right:
            nail_center_x = rightmost[0] - 75
            nail_center_y = rightmost[1]
        elif enters_right and not enters_left:
            nail_center_x = leftmost[0] + 75
            nail_center_y = leftmost[1]
        elif enters_top and not enters_bottom:
            nail_center_x = bottommost[0]
            nail_center_y = bottommost[1] - 75
        elif enters_bottom and not enters_top:
            nail_center_x = topmost[0]
            nail_center_y = topmost[1] + 75
        else:
            nail_center_x = (rightmost[0] + leftmost[0]) // 2
            nail_center_y = (topmost[1] + bottommost[1]) // 2

    # 6. Clamp crop bounding box to keep it inside frame boundaries
    half_w = ROI_WIDTH // 2
    half_h = ROI_HEIGHT // 2

    col_start = int(max(0, nail_center_x - half_w))
    col_end = int(min(w, col_start + ROI_WIDTH))
    if col_end - col_start < ROI_WIDTH:
        col_start = int(max(0, col_end - ROI_WIDTH))

    row_start = int(max(0, nail_center_y - half_h))
    row_end = int(min(h, row_start + ROI_HEIGHT))
    if row_end - row_start < ROI_HEIGHT:
        row_start = int(max(0, row_end - ROI_HEIGHT))

    # Crop the finger mask to use as the background removal mask
    roi_mask = finger_mask[row_start:row_end, col_start:col_end]
    roi_mask = cv2.resize(roi_mask, (ROI_WIDTH, ROI_HEIGHT))

    # Black out any pixels below the finger tip boundary to remove the support stand (only for horizontal fingers)
    if is_horizontal:
        roi_mask[260:, :] = 0

    return (col_start, col_end, row_start, row_end), roi_mask, skin_mask

def crop_roi_with_parameters(frame: np.ndarray, crop_coords: tuple, nail_mask: np.ndarray) -> np.ndarray:
    """
    Applies the crop coordinates and applies background removal (keeps only the finger region).
    """
    col_start, col_end, row_start, row_end = crop_coords
    roi = frame[row_start:row_end, col_start:col_end]
    roi = cv2.resize(roi, (ROI_WIDTH, ROI_HEIGHT))
    roi_finger_only = cv2.bitwise_and(roi, roi, mask=nail_mask)
    return roi_finger_only
