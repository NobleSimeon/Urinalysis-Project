import cv2
import time
import json
import numpy as np

import config
from utils.io import ensure_output_folder
from model.detector import UrineDetector
from calibration.chart import prepare_reference_mapping
from strip.segmentation import segment_strip_into_pads
from strip.analysis import interpret_match_labels, analyze_analyte_color
from visualization.annotations import save_all_outputs_modular

def main():
    ensure_output_folder()
    
    # Initialize Detector
    detector = UrineDetector()

    calibrated = False
    ref_map = {}

    print("Initial calibration attempt...")
    try:
        # visualize=True in original saves an image, we keep this behavior 
        # but it writes to output folder via the imported function logic if triggered
        ref_map = prepare_reference_mapping(config.CALIBRATION_IMAGE_PATH, visualize=True)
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

        dets = detector.detect(frame, conf=0.35)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        force_cal = (key == ord('c'))

        chart_box = next((d for d in dets if d['label'] == config.REF_LABEL), None)
        strip_box = next((d for d in dets if d['label'] == config.STRIP_LABEL), None)

        # Calibration Logic
        if (chart_box or force_cal) and (time.time() - last_cal > 1.5):
            last_cal = time.time()
            roi = None
            if chart_box:
                x,y,w,h = chart_box['bbox']
                roi = frame[y:y+h, x:x+w]
            if roi is None:
                roi = cv2.imread(config.CALIBRATION_IMAGE_PATH)
            if roi is not None:
                try:
                    ref_map = prepare_reference_mapping(roi, visualize=True)
                    calibrated = True
                    print("Re-calibration successful")
                except Exception as e:
                    print("Re-calibration failed:", e)

        # Strip Logic
        if strip_box:
            x, y, w, h = strip_box['bbox']
            strip_roi = frame[y:y+h, x:x+w]
            if strip_roi.size == 0:
                continue

            pads = segment_strip_into_pads(strip_roi, expected_pads=len(config.ANALYTE_ORDER))
            print(f"Strip detected → {len(pads)} pads segmented")

            match_results = {}
            if calibrated and ref_map:
                for idx, pad in enumerate(pads):
                    px, py, pw, ph = pad
                    crop = strip_roi[py:py+ph, px:px+pw]
                    # --- RESTORED LOGIC FOR 'INNER' ---
                    ch, cw = crop.shape[:2]
                    inner_y1 = max(0, int(0.15*ch))
                    inner_y2 = min(ch, int(0.85*ch))
                    inner_x1 = max(0, int(0.15*cw))
                    inner_x2 = min(cw, int(0.85*cw))
                    inner = crop[inner_y1:inner_y2, inner_x1:inner_x2]
                    
                    if inner.size == 0:
                        inner = crop
                    # ----------------------------------
                    mean_bgr = cv2.mean(inner)[:3]
                    mean_lab = cv2.cvtColor(np.uint8([[mean_bgr]]), cv2.COLOR_BGR2LAB)[0][0].astype(float)
                    
                    analyte = config.ANALYTE_ORDER[idx] if idx < len(config.ANALYTE_ORDER) else f"pad_{idx}"
                    refs = ref_map.get(analyte, [])
                    
                    if refs:
                        # NEW: Use the smart analysis function
                        best_lbl, best_d, status = analyze_analyte_color(analyte, mean_lab, refs)
                        match_results[analyte] = (best_lbl, best_d, status)

                # NEW LINE (Unpack 5 values):
                diagnoses, confidences, result_dict, med_summary, lay_summary = interpret_match_labels(match_results)
                print("Analysis complete → Diagnoses generated")

                # Save everything (Pass the new summaries)
                save_all_outputs_modular(
                    strip_roi, pads, ref_map, match_results, 
                    diagnoses, result_dict, confidences, 
                    med_summary, lay_summary  # <--- Pass them here
                )
            else:
                print("No calibration → saving segmented strip only")
                # Update this fallback call too! Pass empty strings for summaries.
                save_all_outputs_modular(
                    strip_roi, pads, None, {}, [], {}, {}, 
                    "Calibration missing", "Calibration missing"
                )

        # Live view visualization
        for d in dets:
            bx, by, bw, bh = d['bbox']
            cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), (0,255,0), 2)
            cv2.putText(frame, f"{d['label']} {d['conf']:.2f}", (bx, by-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        cv2.imshow("Urine Strip Diagnosis", frame)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()