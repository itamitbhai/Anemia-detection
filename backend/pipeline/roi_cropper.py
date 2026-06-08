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

    h, w = frame.shape[:2]
    
    # Convert to int16 to avoid underflow in subtraction
    frame_cast = frame.astype(np.int16)
    b, g, r = cv2.split(frame_cast)

    # 1. Skin color detection: R > G and R > B with a margin of 4
    # This separates the finger from grey shadows and neutral background.
    skin_mask = ((r - g > 4) & (r - b > 4)).astype(np.uint8) * 255

    # 2. Morphological operations: erosion followed by dilation to clean up mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    eroded = cv2.erode(skin_mask, kernel, iterations=1)
    dilated = cv2.dilate(eroded, kernel, iterations=3)

    # 3. Contour detection
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        logger.warning("No contours found in the frame.")
        return None, skin_mask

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

    # 5. Determine finger orientation and find fingertip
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

    # Identify nail bed center
    if enters_left and not enters_right:
        # Points right: nail is to the left of the rightmost tip
        nail_center_x = rightmost[0] - 75
        nail_center_y = rightmost[1]
    elif enters_right and not enters_left:
        # Points left: nail is to the right of the leftmost tip
        nail_center_x = leftmost[0] + 75
        nail_center_y = leftmost[1]
    elif enters_top and not enters_bottom:
        # Points down: nail is above the bottommost tip
        nail_center_x = bottommost[0]
        nail_center_y = bottommost[1] - 75
    elif enters_bottom and not enters_top:
        # Points up: nail is below the topmost tip
        nail_center_x = topmost[0]
        nail_center_y = topmost[1] + 75
    else:
        # Undetermined: use midpoint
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

    # Crop frame and mask
    roi = frame[row_start:row_end, col_start:col_end]
    roi_mask = finger_mask[row_start:row_end, col_start:col_end]

    # Safety resize to ensure exact requested output size
    roi = cv2.resize(roi, (ROI_WIDTH, ROI_HEIGHT))
    roi_mask = cv2.resize(roi_mask, (ROI_WIDTH, ROI_HEIGHT))

    # Apply background removal (finger only)
    roi_finger_only = cv2.bitwise_and(roi, roi, mask=roi_mask)

    # 7. Nail Bed Segmentation within the finger crop
    crop_finger_mask = (roi_finger_only[:, :, 0] > 0) | (roi_finger_only[:, :, 1] > 0) | (roi_finger_only[:, :, 2] > 0)
    if not np.any(crop_finger_mask):
        return roi_finger_only, skin_mask

    # Convert to YCrCb and extract Cr channel
    ycrcb = cv2.cvtColor(roi_finger_only, cv2.COLOR_BGR2YCrCb)
    cr = ycrcb[:, :, 1]
    
    # Otsu thresholding on Cr of finger pixels
    cr_finger = cr[crop_finger_mask]
    otsu_val, _ = cv2.threshold(cr_finger, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Refined threshold to isolate only the nail bed (+7 offset)
    thresh_val = int(otsu_val + 7)
    _, bin_img = cv2.threshold(cr, thresh_val, 255, cv2.THRESH_BINARY)
    bin_img[~crop_finger_mask] = 0

    # Clean mask morphologically
    bin_img = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, kernel)
    bin_img = cv2.morphologyEx(bin_img, cv2.MORPH_OPEN, kernel)

    # Find nail contours
    nail_contours, _ = cv2.findContours(bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not nail_contours:
        return np.zeros_like(roi), skin_mask

    # Select the largest contour that does not touch the left edge (skin connector)
    valid_contours = []
    for c in nail_contours:
        x_c, y_c, w_c, h_c = cv2.boundingRect(c)
        if x_c > 2: # does not touch left edge
            valid_contours.append(c)

    if valid_contours:
        best_contour = max(valid_contours, key=cv2.contourArea)
    else:
        best_contour = max(nail_contours, key=cv2.contourArea)

    # Create smooth nail mask
    nail_mask = np.zeros_like(cr)
    cv2.drawContours(nail_mask, [best_contour], -1, 255, -1)
    nail_mask = cv2.dilate(nail_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)

    # Mask the cropped ROI to keep ONLY the nail
    roi_nail_only = cv2.bitwise_and(roi, roi, mask=nail_mask)

    return roi_nail_only, skin_mask

def select_roi_batch(frames: list) -> list:

    rois = []
    for idx, frame in enumerate(frames):
        roi, _ = select_roi_single(frame)
        if roi is None:
            # Fallback center-crop
            h, w = frame.shape[:2]
            r0 = max(0, (h - ROI_HEIGHT) // 2) 
            c0 = max(0, (w - ROI_WIDTH) // 2) 
            roi = frame[r0:r0 + ROI_HEIGHT, c0:c0 + ROI_WIDTH]
            roi = cv2.resize(roi, (ROI_WIDTH, ROI_HEIGHT))
            logger.warning(f"Frame {idx}: ROI detection failed, using fallback center crop.")
        rois.append(roi)
    logger.info(f"ROI Selection complete: Cropped {len(rois)} frames successfully.")
    return rois
