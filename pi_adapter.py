import cv2
import numpy as np
import base64
import config
from model.detector import UrineDetector
from calibration.chart import prepare_reference_mapping, extract_patches_from_chart_image
from strip.segmentation import segment_strip_into_pads
from strip.analysis import interpret_match_labels, analyze_analyte_color

class UrineAnalysisEngine:
    def __init__(self):
        print("Initializing Engine for Raspberry Pi...")
        
        # 1. Load YOLO Model
        self.detector = UrineDetector()
        
        # 2. Load Reference Chart Logic
        print(f"Loading Calibration Logic: {config.CALIBRATION_IMAGE_PATH}")
        try:
            self.ref_map = prepare_reference_mapping(config.CALIBRATION_IMAGE_PATH, visualize=False)
            if not self.ref_map:
                print("WARNING: Calibration failed. Results might be inaccurate.")
        except Exception as e:
            print(f"CRITICAL: Calibration Logic Failed. {e}")
            self.ref_map = {}

        # 3. Generate Visual Reference Chart (One-time setup)
        # We generate this once so we can send it to Medical Users instantly.
        print("Generating Visual Reference Chart...")
        self.ref_chart_b64 = self._generate_annotated_chart()

    def _generate_annotated_chart(self):
        """Helper to load, draw boxes, and base64 encode the reference chart."""
        try:
            # Load the raw chart image
            chart_img = cv2.imread(config.CALIBRATION_IMAGE_PATH)
            if chart_img is None:
                return ""
            
            # Use your existing function to find the color blocks
            patches = extract_patches_from_chart_image(chart_img)
            
            # Draw Green Boxes around every detected color block
            vis_chart = chart_img.copy()
            for p in patches:
                x, y, w, h = p['bbox']
                cv2.rectangle(vis_chart, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Encode to Base64 (JPEG)
            _, buffer = cv2.imencode('.jpg', vis_chart)
            return base64.b64encode(buffer).decode('utf-8')
        except Exception as e:
            print(f"Error generating visual chart: {e}")
            return ""

    def process_image(self, image_matrix):
        """
        Input: Open CV Image (from Pi Camera)
        Output: JSON Result Dictionary
        """
        # 1. Run Detection
        dets = self.detector.detect(image_matrix, conf=0.35)
        
        # Find the strip in the image
        strip_box = next((d for d in dets if d['label'] == config.STRIP_LABEL), None)
        
        if not strip_box:
            return {"error": "No test strip detected. Please align strip inside the box."}

        # 2. Crop & Visualize
        x, y, w, h = strip_box['bbox']
        
        # CRITICAL: We crop a CLEAN copy for analysis first
        strip_roi = image_matrix[y:y+h, x:x+w].copy()

        # VISUALIZATION: We draw the Green Box on the MAIN image 
        # (This modifies the image 'in-place' so the phone sees the box)
        cv2.rectangle(image_matrix, (x, y), (x+w, y+h), (0, 255, 0), 4)
        cv2.putText(image_matrix, "Strip Detected", (x, y-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        # 3. Segment into Pads
        pads = segment_strip_into_pads(strip_roi, expected_pads=len(config.ANALYTE_ORDER))
        
        if len(pads) != len(config.ANALYTE_ORDER):
            print(f"Warning: Found {len(pads)} pads, expected {len(config.ANALYTE_ORDER)}")

        # 4. Color Analysis
        match_results = {}
        if self.ref_map:
            for idx, pad in enumerate(pads):
                if idx >= len(config.ANALYTE_ORDER): break
                
                px, py, pw, ph = pad
                pad_crop = strip_roi[py:py+ph, px:px+pw]
                
                # Center Sampling Logic
                ch, cw = pad_crop.shape[:2]
                inner = pad_crop[int(0.15*ch):int(0.85*ch), int(0.15*cw):int(0.85*cw)]
                if inner.size == 0: inner = pad_crop
                
                mean_bgr = cv2.mean(inner)[:3]
                mean_lab = cv2.cvtColor(np.uint8([[mean_bgr]]), cv2.COLOR_BGR2LAB)[0][0].astype(float)
                
                analyte_name = config.ANALYTE_ORDER[idx]
                refs = self.ref_map.get(analyte_name, [])
                
                if refs:
                    best_lbl, best_d, status = analyze_analyte_color(analyte_name, mean_lab, refs)
                    match_results[analyte_name] = (best_lbl, best_d, status)

            # 5. Generate Diagnoses
            diagnoses, confidences, result_dict, med_summary, lay_summary = interpret_match_labels(match_results)
            
            return {
                "success": True,
                "results": result_dict,
                "diagnosis_med": med_summary,
                "diagnosis_lay": lay_summary,
                "ref_chart_image": self.ref_chart_b64 # Send the pre-generated chart
            }
            
        else:
            return {"error": "System not calibrated."}

