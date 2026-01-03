"""
urine_diagnosis.py

Final version with:
- Strip detection → tight pad segmentation → save segmented strip with boxes
- Reference chart calibration → save annotated chart with boxes around patches
- Color matching → diagnosis results
- All outputs saved in 'final_output' folder (strip image, chart image, JSON result)
- JSON printed to terminal and saved to file

Controls:
    c : force re-calibration
    q : quit
"""

import os
import cv2
import numpy as np
import math
import time
import json
from datetime import datetime
from ultralytics import YOLO
from sklearn.cluster import KMeans
from scipy.signal import find_peaks_cwt
from skimage import color, filters, morphology

# -----------------------
# CONFIG
# -----------------------
YOLO_MODEL_PATH = "runs/detect/train/weights/best.pt"
CALIBRATION_IMAGE_PATH = os.path.join(os.path.dirname(__file__), "reference_chart2.png")

OUTPUT_FOLDER = "final_output"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

SEGMENTED_STRIP_TEMPLATE = os.path.join(OUTPUT_FOLDER, "segmented_strip_{timestamp}.png")
ANNOTATED_CHART_TEMPLATE = os.path.join(OUTPUT_FOLDER, "annotated_reference_chart_{timestamp}.png")
RESULT_JSON_TEMPLATE = os.path.join(OUTPUT_FOLDER, "comparison_result_{timestamp}.json")

REF_LABEL = "Reference_Chart"
STRIP_LABEL = "Urine Dipstick Test Strip"

ANALYTE_ORDER = [
    "Leukocytes", "Nitrites", "Urobilinogen", "Protein", "pH",
    "Blood", "SpecificGravity", "Ketone", "Bilirubin", "Glucose"
]

ANALYTE_LEVEL_LABELS = {
    "Leukocytes": ["Negative", "Trace", "Small", "Moderate", "Large"],
    "Nitrites": ["Negative", "Positive", "Positive", "Positive", "Positive"],
    "Urobilinogen": ["Normal", "Normal", "16", "32", "64", "128"],
    "Protein": ["Negative", "Trace", "0.3", "1.0", "3.0", ">=20"],
    "pH": ["5.0", "6.0", "6.5", "7.0", "7.5", "8.0", "8.5"],
    "Blood": ["Negative", "Non-Hemolyzed Trace", "Trace", "Small", "Moderate", "Large"],
    "SpecificGravity": ["1.000", "1.005", "1.010", "1.015", "1.020", "1.025", "1.030"],
    "Ketone": ["Negative", "Trace", "0.5", "1.5", "4.0", "8.0", "16.0"],
    "Bilirubin": ["Negative", "Negative", "Small", "Moderate", "Large"],
    "Glucose": ["Negative", "Trace", "15", "30", "60", "110", ">=500"]
}

DIAGNOSIS_TEXT = {
    "Leukocytes": "UTI / urinary tract inflammation (leukocytes present)",
    "Nitrites": "Bacteriuria - indicative of urinary tract infection (nitrites positive)",
    "Urobilinogen": "Elevated urobilinogen - possible liver disease or hemolysis",
    "Protein": "Proteinuria - possible kidney damage or disease",
    "pH": "Abnormal urinary pH - acid-base imbalance (check values)",
    "Blood": "Hematuria - blood in urine (possible kidney/urinary tract bleeding)",
    "SpecificGravity": "Abnormal urine concentration - check hydration or kidney function",
    "Ketone": "Ketones present - abnormal fat metabolism (check for diabetes/ketoacidosis)",
    "Bilirubin": "Bilirubin present - possible liver dysfunction or bile duct problem",
    "Glucose": "Glucosuria - elevated urinary glucose (suggestive of diabetes)"
}

MAX_MATCH_DISTANCE = 18.0
LOW_CONF_DISTANCE = 30.0
PAD_MIN_AREA = 350

# -----------------------
# Utility functions
# -----------------------
def rgb_to_lab_vector(rgb_tuple):
    r, g, b = rgb_tuple
    arr = np.uint8([[[b, g, r]]])
    lab = cv2.cvtColor(arr, cv2.COLOR_BGR2LAB)[0,0].astype(float)
    return lab

def _deg2rad(deg):
    return deg * (math.pi / 180.0)

def _rad2deg(rad):
    return rad * (180.0 / math.pi)

def ciede2000(Lab_1, Lab_2):
    L1, a1, b1 = float(Lab_1[0]), float(Lab_1[1]), float(Lab_1[2])
    L2, a2, b2 = float(Lab_2[0]), float(Lab_2[1]), float(Lab_2[2])
    avg_L = 0.5*(L1+L2)
    C1 = math.sqrt(a1*a1 + b1*b1)
    C2 = math.sqrt(a2*a2 + b2*b2)
    avg_C = 0.5*(C1+C2)
    G = 0.5*(1 - math.sqrt((avg_C**7)/(avg_C**7 + 25**7)))
    a1p = (1+G)*a1
    a2p = (1+G)*a2
    C1p = math.sqrt(a1p*a1p + b1*b1)
    C2p = math.sqrt(a2p*a2p + b2*b2)
    h1p = math.atan2(b1, a1p) if C1p != 0 else 0.0
    h2p = math.atan2(b2, a2p) if C2p != 0 else 0.0
    if h1p < 0: h1p += 2*math.pi
    if h2p < 0: h2p += 2*math.pi
    dLp = L2 - L1
    dCp = C2p - C1p
    dhp = 0.0
    if C1p*C2p == 0:
        dhp = 0.0
    else:
        dh = h2p - h1p
        if abs(dh) <= math.pi:
            dhp = dh
        elif dh > math.pi:
            dhp = dh - 2*math.pi
        else:
            dhp = dh + 2*math.pi
    dHp = 2 * math.sqrt(C1p*C2p) * math.sin(dhp/2.0)
    avg_Lp = 0.5*(L1 + L2)
    avg_Cp = 0.5*(C1p + C2p)
    if C1p*C2p == 0:
        avg_hp = h1p + h2p
    else:
        dh = abs(h1p - h2p)
        if dh <= math.pi:
            avg_hp = 0.5*(h1p + h2p)
        else:
            if (h1p + h2p) < 2*math.pi:
                avg_hp = 0.5*(h1p + h2p + 2*math.pi)
            else:
                avg_hp = 0.5*(h1p + h2p - 2*math.pi)
    T = (1 - 0.17*math.cos(avg_hp - _deg2rad(30)) +
         0.24*math.cos(2*avg_hp) +
         0.32*math.cos(3*avg_hp + _deg2rad(6)) -
         0.20*math.cos(4*avg_hp - _deg2rad(63)))
    delta_ro = 30 * math.exp(-(((_rad2deg(avg_hp) - 275)/25.0)**2))
    RC = 2 * math.sqrt((avg_Cp**7)/(avg_Cp**7 + 25**7))
    SL = 1 + (0.015*((avg_Lp - 50)**2))/math.sqrt(20 + ((avg_Lp - 50)**2))
    SC = 1 + 0.045*avg_Cp
    SH = 1 + 0.015*avg_Cp*T
    RT = -math.sin(_deg2rad(2*delta_ro))*RC
    KL = KC = KH = 1.0
    deltaE = math.sqrt((dLp/(KL*SL))**2 + (dCp/(KC*SC))**2 + (dHp/(KH*SH))**2 + RT*(dCp/(KC*SC))*(dHp/(KH*SH)))
    return float(deltaE)

# -----------------------
# Chart calibration
# -----------------------
def extract_patches_from_chart_image(img_bgr, expected_patches=30):
    img = img_bgr.copy()
    h, w = img.shape[:2]
    blur = cv2.GaussianBlur(img, (3,3), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
    samples = lab.reshape((-1,3)).astype(np.float32)
    K = min(40, max(6, expected_patches))
    km = KMeans(n_clusters=K, random_state=0).fit(samples)
    labels = km.labels_.reshape((h, w))
    centers = km.cluster_centers_.astype(np.uint8)
    patches = []
    for i in range(centers.shape[0]):
        mask = (labels == i).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7,7), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < PAD_MIN_AREA:
                continue
            x,y,ww,hh = cv2.boundingRect(cnt)
            crop = img[y:y+hh, x:x+ww]
            mean_bgr = cv2.mean(crop)[:3]
            mean_hsv = cv2.cvtColor(np.uint8([[mean_bgr]]), cv2.COLOR_BGR2HSV)[0][0]
            if mean_hsv[1] < 40:  # low saturation → skip text/background
                continue
            mean_lab = cv2.cvtColor(np.uint8([[mean_bgr]]), cv2.COLOR_BGR2LAB).reshape(3).astype(float)
            patches.append({'bbox': (x,y,ww,hh), 'lab': mean_lab, 'mean_bgr': mean_bgr, 'area': area})
    return sorted(patches, key=lambda p: (p['bbox'][1], p['bbox'][0]))

def prepare_reference_mapping(img_or_path, expected_rows=10, visualize=False):
    if isinstance(img_or_path, str):
        img = cv2.imread(img_or_path)
        if img is None:
            raise FileNotFoundError(f"Chart not found: {img_or_path}")
    else:
        img = img_or_path

    patches = extract_patches_from_chart_image(img)
    if not patches:
        raise RuntimeError("No color patches detected")

    centers = np.array([p['bbox'][1] + p['bbox'][3]/2 for p in patches]).reshape(-1,1)
    try:
        km = KMeans(n_clusters=min(expected_rows, max(2, len(patches))), random_state=0).fit(centers)
        labels = km.labels_
        row_groups = {}
        for i, lab in enumerate(labels):
            row_groups.setdefault(int(lab), []).append(patches[i])
        ordered_rows = sorted(row_groups.items(), key=lambda kv: np.mean([p['bbox'][1] for p in kv[1]]))
        mapping = {}
        for idx, (_, plist) in enumerate(ordered_rows):
            analyte = ANALYTE_ORDER[idx] if idx < len(ANALYTE_ORDER) else f"custom_{idx}"
            plist_sorted = sorted(plist, key=lambda p: p['bbox'][0])
            levels_list = ANALYTE_LEVEL_LABELS.get(analyte, [])
            levels = []
            for j, p in enumerate(plist_sorted):
                label = levels_list[j] if j < len(levels_list) else f"level_{j}"
                levels.append((label, p['lab']))
            mapping[analyte] = levels

        if visualize:
            annotated = img.copy()
            for idx, (_, plist) in enumerate(ordered_rows):
                analyte = ANALYTE_ORDER[idx] if idx < len(ANALYTE_ORDER) else f"custom_{idx}"
                plist_sorted = sorted(plist, key=lambda p: p['bbox'][0])
                levels_list = ANALYTE_LEVEL_LABELS.get(analyte, [])
                for j, p in enumerate(plist_sorted):
                    x, y, w, h = p['bbox']
                    cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    label = levels_list[j] if j < len(levels_list) else f"level_{j}"
                    cv2.putText(annotated, f"{analyte}: {label}", (x, y-10 if y>20 else y+h+15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = ANNOTATED_CHART_TEMPLATE.format(timestamp=timestamp)
            cv2.imwrite(save_path, annotated)
            print(f"Annotated reference chart saved: {save_path}")

        return mapping
    except Exception as e:
        print("Clustering failed, using fallback split:", e)
        mapping = {}
        N = len(ANALYTE_ORDER)
        per_row = max(1, len(patches)//N)
        for i, analyte in enumerate(ANALYTE_ORDER):
            slice_patches = patches[i*per_row:(i+1)*per_row]
            levels_list = ANALYTE_LEVEL_LABELS.get(analyte, [])
            levels = [(levels_list[j] if j < len(levels_list) else f"level_{j}", p['lab']) for j, p in enumerate(slice_patches)]
            mapping[analyte] = levels
        return mapping

# -----------------------
# Strip segmentation - improved tight bounding boxes
# -----------------------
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

# -----------------------
# Matching and interpretation
# -----------------------
def match_lab_to_levels(lab_vec, reference_levels):
    best_d = float('inf')
    best_label = None
    for lbl, lab_ref in reference_levels:
        d = ciede2000(lab_vec, lab_ref)
        if d < best_d:
            best_d = d
            best_label = lbl
    return best_label, best_d

def interpret_match_labels(match_dict):
    diagnoses = []
    confidences = {}
    result_dict = {}
    for analyte, (lbl, dist) in match_dict.items():
        if lbl is None:
            result_dict[analyte] = "N/A"
            confidences[analyte] = 0.0
            continue

        level_num = 0
        if lbl.startswith("level_"):
            try:
                level_num = int(lbl.split("_")[1])
            except:
                level_num = 0
        else:
            if "Negative" in lbl or "Normal" in lbl:
                level_num = 0
            else:
                level_num = 1

        if dist <= MAX_MATCH_DISTANCE:
            conf = max(0.6, 1.0 - dist/(MAX_MATCH_DISTANCE*1.6))
        elif dist <= LOW_CONF_DISTANCE:
            conf = 0.35
        else:
            conf = 0.08

        confidences[analyte] = conf
        result_dict[analyte] = lbl

        if level_num == 0:
            continue

        diag_text = DIAGNOSIS_TEXT.get(analyte, f"{analyte} abnormal")
        severity = f" ({lbl})" if not lbl.startswith("level_") else ""
        diagnoses.append(f"{analyte}: {diag_text}{severity} [conf:{conf:.2f}]")

    return diagnoses, confidences, result_dict

# -----------------------
# Save all outputs
# -----------------------
def save_all_outputs(strip_roi, pads, ref_map, match_results, diagnoses, result_dict):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 1. Segmented strip
    annotated_strip = strip_roi.copy()
    h, w = annotated_strip.shape[:2]
    for idx, pad in enumerate(pads):
        px, py, pw, ph = pad
        cv2.rectangle(annotated_strip, (px, py), (px + pw, py + ph), (0, 255, 0), 2)
        if idx < len(ANALYTE_ORDER):
            text = ANALYTE_ORDER[idx]
            text_y = py - 10 if py > 10 else py + ph + 20
            cv2.putText(annotated_strip, text, (px, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    strip_path = SEGMENTED_STRIP_TEMPLATE.format(timestamp=timestamp)
    cv2.imwrite(strip_path, annotated_strip)
    print(f"Segmented strip saved: {strip_path}")

    # 2. Annotated reference chart (if calibrated)
    if ref_map:
        chart_img = cv2.imread(CALIBRATION_IMAGE_PATH)
        if chart_img is not None:
            annotated_chart = chart_img.copy()
            # Re-run patch extraction for visualization
            patches = extract_patches_from_chart_image(chart_img)
            centers = np.array([p['bbox'][1] + p['bbox'][3]/2 for p in patches]).reshape(-1,1)
            km = KMeans(n_clusters=len(ANALYTE_ORDER), random_state=0).fit(centers)
            labels = km.labels_
            row_groups = {}
            for i, lab in enumerate(labels):
                row_groups.setdefault(int(lab), []).append(patches[i])
            ordered_rows = sorted(row_groups.items(), key=lambda kv: np.mean([p['bbox'][1] for p in kv[1]]))
            for idx, (_, plist) in enumerate(ordered_rows):
                analyte = ANALYTE_ORDER[idx] if idx < len(ANALYTE_ORDER) else f"custom_{idx}"
                plist_sorted = sorted(plist, key=lambda p: p['bbox'][0])
                levels_list = ANALYTE_LEVEL_LABELS.get(analyte, [])
                for j, p in enumerate(plist_sorted):
                    x, y, w, h = p['bbox']
                    cv2.rectangle(annotated_chart, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    label = levels_list[j] if j < len(levels_list) else f"level_{j}"
                    cv2.putText(annotated_chart, f"{analyte}: {label}", (x, y-10 if y>20 else y+h+15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            chart_path = ANNOTATED_CHART_TEMPLATE.format(timestamp=timestamp)
            cv2.imwrite(chart_path, annotated_chart)
            print(f"Annotated reference chart saved: {chart_path}")

    # 3. JSON result
    json_data = {
        "timestamp": timestamp,
        "results": result_dict,
        "diagnoses": diagnoses,
        "confidences": confidences
    }
    json_path = RESULT_JSON_TEMPLATE.format(timestamp=timestamp)
    with open(json_path, 'w') as f:
        json.dump(json_data, f, indent=4)
    print(f"Comparison result saved: {json_path}")
    print("Diagnosis JSON:")
    print(json.dumps(json_data, indent=2))

# -----------------------
# MAIN pipeline
# -----------------------
def main():
    print("Loading YOLO model...")
    ymodel = YOLO(YOLO_MODEL_PATH)
    print("YOLO model loaded. Labels:", ymodel.names)

    calibrated = False
    ref_map = {}

    print("Initial calibration attempt...")
    try:
        ref_map = prepare_reference_mapping(CALIBRATION_IMAGE_PATH, expected_rows=len(ANALYTE_ORDER), visualize=True)
        calibrated = True
        print("Initial calibration successful")
    except Exception as e:
        print("Initial calibration failed:", e)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    last_cal = time.time()
    print("Press 'c' to force re-calibration, 'q' to quit")
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        results = ymodel.predict(source=frame, conf=0.35, verbose=False)
        dets = []
        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf)
                cls_id = int(box.cls)
                label = ymodel.names[cls_id]
                dets.append({'label': label, 'bbox': (xyxy[0], xyxy[1], xyxy[2]-xyxy[0], xyxy[3]-xyxy[1]), 'conf': conf})

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        force_cal = (key == ord('c'))

        chart_box = next((d for d in dets if d['label'] == REF_LABEL), None)
        strip_box = next((d for d in dets if d['label'] == STRIP_LABEL), None)

        if (chart_box or force_cal) and (time.time() - last_cal > 1.5):
            last_cal = time.time()
            roi = None
            if chart_box:
                x,y,w,h = chart_box['bbox']
                roi = frame[y:y+h, x:x+w]
            if roi is None:
                roi = cv2.imread(CALIBRATION_IMAGE_PATH)
            if roi is not None:
                try:
                    ref_map = prepare_reference_mapping(roi, expected_rows=len(ANALYTE_ORDER), visualize=True)
                    calibrated = True
                    print("Re-calibration successful")
                except Exception as e:
                    print("Re-calibration failed:", e)

        if strip_box:
            x, y, w, h = strip_box['bbox']
            strip_roi = frame[y:y+h, x:x+w]
            if strip_roi.size == 0:
                continue

            pads = segment_strip_into_pads(strip_roi, expected_pads=len(ANALYTE_ORDER))
            print(f"Strip detected → {len(pads)} pads segmented")

            match_results = {}
            if calibrated and ref_map:
                for idx, pad in enumerate(pads):
                    px, py, pw, ph = pad
                    crop = strip_roi[py:py+ph, px:px+pw]
                    if crop.size == 0:
                        continue
                    ch, cw = crop.shape[:2]
                    inner_y1 = max(0, int(0.15*ch))
                    inner_y2 = min(ch, int(0.85*ch))
                    inner_x1 = max(0, int(0.15*cw))
                    inner_x2 = min(cw, int(0.85*cw))
                    inner = crop[inner_y1:inner_y2, inner_x1:inner_x2]
                    if inner.size == 0:
                        inner = crop
                    mean_bgr = cv2.mean(inner)[:3]
                    mean_lab = cv2.cvtColor(np.uint8([[mean_bgr]]), cv2.COLOR_BGR2LAB)[0][0].astype(float)
                    analyte = ANALYTE_ORDER[idx] if idx < len(ANALYTE_ORDER) else f"pad_{idx}"
                    refs = ref_map.get(analyte, [])
                    if refs:
                        best_lbl, best_d = match_lab_to_levels(mean_lab, refs)
                        match_results[analyte] = (best_lbl, best_d)

                diagnoses, confidences, result_dict = interpret_match_labels(match_results)
                print("\nDiagnosis Results:")
                print(json.dumps(result_dict, indent=2))

                # Save everything
                save_all_outputs(strip_roi, pads, ref_map, match_results, diagnoses, result_dict)
            else:
                print("No calibration → saving segmented strip only")
                save_all_outputs(strip_roi, pads, None, {}, [], {})

        # Live view
        for d in dets:
            bx, by, bw, bh = d['bbox']
            cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), (0,255,0), 2)
            cv2.putText(frame, f"{d['label']} {d['conf']:.2f}", (bx, by-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        cv2.imshow("Urine Strip Diagnosis", frame)

    cap.release()
    cv2.destroyAllWindows()

def save_all_outputs(strip_roi, pads, ref_map, match_results, diagnoses, result_dict):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 1. Segmented strip
    annotated_strip = strip_roi.copy()
    h, w = annotated_strip.shape[:2]
    for idx, pad in enumerate(pads):
        px, py, pw, ph = pad
        cv2.rectangle(annotated_strip, (px, py), (px + pw, py + ph), (0, 255, 0), 2)
        if idx < len(ANALYTE_ORDER):
            text = ANALYTE_ORDER[idx]
            text_y = py - 10 if py > 10 else py + ph + 20
            cv2.putText(annotated_strip, text, (px, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    strip_path = SEGMENTED_STRIP_TEMPLATE.format(timestamp=timestamp)
    cv2.imwrite(strip_path, annotated_strip)
    print(f"Segmented strip saved: {strip_path}")

    # 2. Annotated reference chart
    if ref_map:
        chart_img = cv2.imread(CALIBRATION_IMAGE_PATH)
        if chart_img is not None:
            annotated_chart = chart_img.copy()
            patches = extract_patches_from_chart_image(chart_img)
            centers = np.array([p['bbox'][1] + p['bbox'][3]/2 for p in patches]).reshape(-1,1)
            km = KMeans(n_clusters=len(ANALYTE_ORDER), random_state=0).fit(centers)
            labels = km.labels_
            row_groups = {}
            for i, lab in enumerate(labels):
                row_groups.setdefault(int(lab), []).append(patches[i])
            ordered_rows = sorted(row_groups.items(), key=lambda kv: np.mean([p['bbox'][1] for p in kv[1]]))
            for idx, (_, plist) in enumerate(ordered_rows):
                analyte = ANALYTE_ORDER[idx] if idx < len(ANALYTE_ORDER) else f"custom_{idx}"
                plist_sorted = sorted(plist, key=lambda p: p['bbox'][0])
                levels_list = ANALYTE_LEVEL_LABELS.get(analyte, [])
                for j, p in enumerate(plist_sorted):
                    x, y, w, h = p['bbox']
                    cv2.rectangle(annotated_chart, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    label = levels_list[j] if j < len(levels_list) else f"level_{j}"
                    cv2.putText(annotated_chart, f"{analyte}: {label}", (x, y-10 if y>20 else y+h+15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            chart_path = ANNOTATED_CHART_TEMPLATE.format(timestamp=timestamp)
            cv2.imwrite(chart_path, annotated_chart)
            print(f"Annotated reference chart saved: {chart_path}")

    # 3. JSON result
    json_data = {
        "timestamp": timestamp,
        "results": result_dict,
        "diagnoses": diagnoses
    }
    json_path = RESULT_JSON_TEMPLATE.format(timestamp=timestamp)
    with open(json_path, 'w') as f:
        json.dump(json_data, f, indent=4)
    print(f"Result JSON saved: {json_path}")
    print("Diagnosis JSON:")
    print(json.dumps(json_data, indent=2))

if __name__ == "__main__":
    main()