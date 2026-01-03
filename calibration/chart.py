import cv2
import numpy as np
from sklearn.cluster import KMeans
from datetime import datetime
import config

def extract_patches_from_chart_image(img_bgr, expected_patches=60):
    img = img_bgr.copy()
    h, w = img.shape[:2]
    # Use slight blur to reduce noise
    blur = cv2.GaussianBlur(img, (3,3), 0)
    
    # K-Means segmentation to separate pads from white background/text
    # We use Lab color space for better perceptual separation
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
    samples = lab.reshape((-1,3)).astype(np.float32)
    
    # Increase K to capture subtle patch differences vs background
    K = 50 
    km = KMeans(n_clusters=K, random_state=42).fit(samples)
    labels = km.labels_.reshape((h, w))
    
    patches = []
    # Iterate through clusters to find box-like shapes
    for i in range(K):
        mask = (labels == i).astype(np.uint8)
        # Clean up noise
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < config.PAD_MIN_AREA:
                continue
            
            x,y,ww,hh = cv2.boundingRect(cnt)
            
            # --- FILTERING LOGIC ---
            crop = img[y:y+hh, x:x+ww]
            mean_bgr = cv2.mean(crop)[:3]
            mean_hsv = cv2.cvtColor(np.uint8([[mean_bgr]]), cv2.COLOR_BGR2HSV)[0][0]
            
            # UPGRADE: Smart filter for white/cream pads (Leuko/Nitrite neg)
            # Old logic: if sat < 40 -> skip. This killed white pads.
            # New logic: If Saturation is low, only skip if Value (brightness) is also low (dark grey/black text).
            # If Saturation is low but Value is high (>180), it's likely a white pad -> KEEP IT.
            sat = mean_hsv[1]
            val = mean_hsv[2]
            
            if sat < 25 and val < 150: 
                # Low sat + Dark = Text or Shadow -> Skip
                continue
                
            mean_lab = cv2.cvtColor(np.uint8([[mean_bgr]]), cv2.COLOR_BGR2LAB).reshape(3).astype(float)
            patches.append({'bbox': (x,y,ww,hh), 'lab': mean_lab, 'mean_bgr': mean_bgr, 'area': area})

    # Remove duplicates (overlapping boxes)
    patches = sorted(patches, key=lambda p: (p['bbox'][1], p['bbox'][0]))
    unique_patches = []
    for p in patches:
        if not any(abs(p['bbox'][0] - u['bbox'][0]) < 10 and abs(p['bbox'][1] - u['bbox'][1]) < 10 for u in unique_patches):
            unique_patches.append(p)
            
    return unique_patches

def prepare_reference_mapping(img_or_path, visualize=False):
    if isinstance(img_or_path, str):
        img = cv2.imread(img_or_path)
        if img is None:
            raise FileNotFoundError(f"Chart not found: {img_or_path}")
    else:
        img = img_or_path

    patches = extract_patches_from_chart_image(img)
    if not patches:
        raise RuntimeError("No color patches detected")

    # Group into rows based on Y-coordinate
    centers = np.array([p['bbox'][1] + p['bbox'][3]/2 for p in patches]).reshape(-1,1)
    
    # We expect 10 rows for the standard 10-parameter strip
    try:
        km = KMeans(n_clusters=10, random_state=42).fit(centers)
        labels = km.labels_
        row_groups = {}
        for i, lab in enumerate(labels):
            row_groups.setdefault(int(lab), []).append(patches[i])
        
        # Sort rows top-to-bottom
        ordered_rows = sorted(row_groups.items(), key=lambda kv: np.mean([p['bbox'][1] for p in kv[1]]))
        
        mapping = {}
        annotated = img.copy() if visualize else None

        for idx, (_, plist) in enumerate(ordered_rows):
            if idx >= len(config.ANALYTE_ORDER):
                break
                
            analyte_name = config.ANALYTE_ORDER[idx]
            analyte_def = config.ANALYTE_DEFINITIONS.get(analyte_name)
            
            if not analyte_def:
                continue

            expected_labels = analyte_def['labels']
            expected_count = len(expected_labels)
            
            # Sort patches left-to-right
            plist_sorted = sorted(plist, key=lambda p: p['bbox'][0])
            
            # Take only the number of patches we expect (closest match to count)
            # If we found more, usually the extras are noise on the right/left
            if len(plist_sorted) > expected_count:
                plist_sorted = plist_sorted[:expected_count] 
            
            # Store mapping
            levels = []
            for j, p in enumerate(plist_sorted):
                label_name = expected_labels[j] if j < expected_count else f"unknown_{j}"
                levels.append((label_name, p['lab']))
                
                if visualize:
                    x, y, w, h = p['bbox']
                    cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.putText(annotated, label_name[:4], (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,255), 1)

            mapping[analyte_name] = levels

        if visualize:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = config.ANNOTATED_CHART_TEMPLATE.format(timestamp=timestamp)
            cv2.imwrite(save_path, annotated)
            print(f"Annotated reference chart saved: {save_path}")

        return mapping

    except Exception as e:
        print("Chart calibration failed:", e)
        return {}