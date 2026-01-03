import cv2
import numpy as np
from scipy.signal import find_peaks_cwt
from skimage import filters

def segment_strip_into_pads(strip_img, expected_pads=10):
    img = strip_img.copy()
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(20, w//2), max(20, h//2)))
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    L = lab[:,:,0].astype(float)
    proj = np.mean(L, axis=1)
    smooth = filters.gaussian(proj, sigma=3)
    grad = np.abs(np.gradient(smooth))
    thr = np.mean(grad) + 0.5 * np.std(grad)
    idxs = np.where(grad > thr)[0]
    idxs_full = sorted(list(set([int(i * (h / smooth.shape[0])) for i in idxs])))

    if len(idxs_full) < expected_pads - 1:
        ph = h // expected_pads
        vertical_slices = [(0, i*ph, w, ph if i < expected_pads-1 else h - i*ph) for i in range(expected_pads)]
    else:
        minima = find_peaks_cwt(-smooth, widths=np.arange(3,25))
        minima_coords = [int(m * (h / smooth.shape[0])) for m in minima if 0 < m < smooth.shape[0]]
        if len(minima_coords) >= expected_pads:
            minima_coords = minima_coords[:expected_pads]
            pad_half = int(h / (2 * expected_pads))
            vertical_slices = []
            for c in minima_coords:
                y0 = max(0, c - pad_half)
                y1 = min(h, c + pad_half)
                vertical_slices.append((0, y0, w, y1 - y0))
        else:
            ph = h // expected_pads
            vertical_slices = [(0, i*ph, w, ph if i < expected_pads-1 else h - i*ph) for i in range(expected_pads)]

    # Refine each vertical slice to tight bounding box around the actual color pad
    pads = []
    for vx, vy, vw, vh in vertical_slices:
        slice_img = img[vy:vy+vh, vx:vx+vw]
        hsv = cv2.cvtColor(slice_img, cv2.COLOR_BGR2HSV)
        # Threshold for colored regions (high saturation + reasonable value)
        mask = cv2.inRange(hsv, (0, 50, 50), (180, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            x, y, ww, hh = cv2.boundingRect(largest)
            # Add small padding to avoid cutting edges
            pad_x = max(0, vx + x - 5)
            pad_y = max(0, vy + y - 5)
            pad_w = min(vw, ww + 10)
            pad_h = min(vh, hh + 10)
            pads.append((pad_x, pad_y, pad_w, pad_h))
        else:
            # Fallback to full slice if no contour found
            pads.append((vx, vy, vw, vh))

    return pads