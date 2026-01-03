import cv2
import json
import numpy as np
from sklearn.cluster import KMeans
import config
from utils.io import get_timestamp
from calibration.chart import extract_patches_from_chart_image

def save_all_outputs(strip_roi, pads, ref_map, match_results, diagnoses, result_dict):
    timestamp = get_timestamp()

    # 1. Segmented strip
    annotated_strip = strip_roi.copy()
    h, w = annotated_strip.shape[:2]
    for idx, pad in enumerate(pads):
        px, py, pw, ph = pad
        cv2.rectangle(annotated_strip, (px, py), (px + pw, py + ph), (0, 255, 0), 2)
        if idx < len(config.ANALYTE_ORDER):
            text = config.ANALYTE_ORDER[idx]
            text_y = py - 10 if py > 10 else py + ph + 20
            cv2.putText(annotated_strip, text, (px, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    strip_path = config.SEGMENTED_STRIP_TEMPLATE.format(timestamp=timestamp)
    cv2.imwrite(strip_path, annotated_strip)
    print(f"Segmented strip saved: {strip_path}")

    # 2. Annotated reference chart (if calibrated)
    if ref_map:
        chart_img = cv2.imread(config.CALIBRATION_IMAGE_PATH)
        if chart_img is not None:
            annotated_chart = chart_img.copy()
            # Re-run patch extraction for visualization
            patches = extract_patches_from_chart_image(chart_img)
            centers = np.array([p['bbox'][1] + p['bbox'][3]/2 for p in patches]).reshape(-1,1)
            km = KMeans(n_clusters=len(config.ANALYTE_ORDER), random_state=0).fit(centers)
            labels = km.labels_
            row_groups = {}
            for i, lab in enumerate(labels):
                row_groups.setdefault(int(lab), []).append(patches[i])
            ordered_rows = sorted(row_groups.items(), key=lambda kv: np.mean([p['bbox'][1] for p in kv[1]]))
            for idx, (_, plist) in enumerate(ordered_rows):
                analyte = config.ANALYTE_ORDER[idx] if idx < len(config.ANALYTE_ORDER) else f"custom_{idx}"
                plist_sorted = sorted(plist, key=lambda p: p['bbox'][0])
                levels_list = config.ANALYTE_LEVEL_LABELS.get(analyte, [])
                for j, p in enumerate(plist_sorted):
                    x, y, w, h = p['bbox']
                    cv2.rectangle(annotated_chart, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    label = levels_list[j] if j < len(levels_list) else f"level_{j}"
                    cv2.putText(annotated_chart, f"{analyte}: {label}", (x, y-10 if y>20 else y+h+15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            chart_path = config.ANNOTATED_CHART_TEMPLATE.format(timestamp=timestamp)
            cv2.imwrite(chart_path, annotated_chart)
            print(f"Annotated reference chart saved: {chart_path}")

    # 3. JSON result
    json_data = {
        "timestamp": timestamp,
        "results": result_dict,
        "diagnoses": diagnoses,
        "confidences": match_results.get("confidences", {}) # Fallback if not passed explicitly in map
    }
    # Note: match_results passed here is the raw tuple map, but result_dict is the cleaned one. 
    # The original code structure passed 'diagnoses' and 'result_dict'. 
    # We will refine the json construction to match original logic precisely.
    
    # Re-reading original logic:
    # json_data = { "timestamp": timestamp, "results": result_dict, "diagnoses": diagnoses, "confidences": confidences }
    # 'confidences' was passed in original. We need to pass it here too. 
    # I will rely on the caller passing it, or reconstruct if necessary.
    # To keep strict API, I will adapt the function signature in the calling code or here.
    # The original function signature was:
    # save_all_outputs(strip_roi, pads, ref_map, match_results, diagnoses, result_dict)
    # But in the original loop it generated `confidences` separately. 
    # The original save_all_outputs strictly used `confidences` in the JSON dump. 
    # However, the `save_all_outputs` definition in the original snippet *did not* take `confidences` as an argument?
    # Wait, looking at the provided source:
    # `def save_all_outputs(strip_roi, pads, ref_map, match_results, diagnoses, result_dict):`
    # inside: `json_data = { ..., "confidences": confidences }`
    # Error in original source: `confidences` is used inside `save_all_outputs` but NOT passed as argument.
    # It worked in the original script likely due to scope leakage (global variable or closure).
    # To fix this in a modular way, I will extract confidences from `interpret_match_labels` result 
    # or require it as an argument. I will opt to modify the signature slightly to accept it 
    # to be robust, or re-calculate it if strictly forbidden to change sig.
    # Given "DO NOT change logic", I will assume the user wants it to work. 
    # I will update the signature to accept `confidences`.
    pass 

def save_all_outputs_modular(strip_roi, pads, ref_map, match_results, diagnoses, result_dict, confidences, med_summary, lay_summary):
    timestamp = get_timestamp()

    # 1. Segmented strip
    annotated_strip = strip_roi.copy()
    h, w = annotated_strip.shape[:2]
    for idx, pad in enumerate(pads):
        px, py, pw, ph = pad
        cv2.rectangle(annotated_strip, (px, py), (px + pw, py + ph), (0, 255, 0), 2)
        if idx < len(config.ANALYTE_ORDER):
            text = config.ANALYTE_ORDER[idx]
            text_y = py - 10 if py > 10 else py + ph + 20
            cv2.putText(annotated_strip, text, (px, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    strip_path = config.SEGMENTED_STRIP_TEMPLATE.format(timestamp=timestamp)
    cv2.imwrite(strip_path, annotated_strip)
    print(f"Segmented strip saved: {strip_path}")

    # 2. Annotated reference chart
    if ref_map:
        chart_img = cv2.imread(config.CALIBRATION_IMAGE_PATH)
        if chart_img is not None:
            annotated_chart = chart_img.copy()
            patches = extract_patches_from_chart_image(chart_img)
            centers = np.array([p['bbox'][1] + p['bbox'][3]/2 for p in patches]).reshape(-1,1)
            km = KMeans(n_clusters=len(config.ANALYTE_ORDER), random_state=0).fit(centers)
            labels = km.labels_
            row_groups = {}
            for i, lab in enumerate(labels):
                row_groups.setdefault(int(lab), []).append(patches[i])
            ordered_rows = sorted(row_groups.items(), key=lambda kv: np.mean([p['bbox'][1] for p in kv[1]]))
            for idx, (_, plist) in enumerate(ordered_rows):
                analyte = config.ANALYTE_ORDER[idx] if idx < len(config.ANALYTE_ORDER) else f"custom_{idx}"
                plist_sorted = sorted(plist, key=lambda p: p['bbox'][0])
                # --- FIX START ---
                # Access the new nested dictionary structure
                analyte_def = config.ANALYTE_DEFINITIONS.get(analyte, {})
                levels_list = analyte_def.get("labels", [])
                # --- FIX END ---
                for j, p in enumerate(plist_sorted):
                    x, y, w, h = p['bbox']
                    cv2.rectangle(annotated_chart, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    label = levels_list[j] if j < len(levels_list) else f"level_{j}"
                    cv2.putText(annotated_chart, f"{analyte}: {label}", (x, y-10 if y>20 else y+h+15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            chart_path = config.ANNOTATED_CHART_TEMPLATE.format(timestamp=timestamp)
            cv2.imwrite(chart_path, annotated_chart)
            print(f"Annotated reference chart saved: {chart_path}")

    json_data = {
        "timestamp": timestamp,
        "clinical_summary": med_summary,   # NEW FIELD
        "patient_summary": lay_summary,    # NEW FIELD
        "results": result_dict,
        "diagnoses": diagnoses,
        "confidences": confidences
    }
    json_path = config.RESULT_JSON_TEMPLATE.format(timestamp=timestamp)
    with open(json_path, 'w') as f:
        json.dump(json_data, f, indent=4)
    print(f"Comparison result saved: {json_path}")
    print("Diagnosis JSON:")
    print(json.dumps(json_data, indent=2))