import cv2
import numpy as np
from sklearn.cluster import KMeans
from datetime import datetime
import config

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
            if area < config.PAD_MIN_AREA:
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
            analyte = config.ANALYTE_ORDER[idx] if idx < len(config.ANALYTE_ORDER) else f"custom_{idx}"
            plist_sorted = sorted(plist, key=lambda p: p['bbox'][0])
            levels_list = config.ANALYTE_LEVEL_LABELS.get(analyte, [])
            levels = []
            for j, p in enumerate(plist_sorted):
                label = levels_list[j] if j < len(levels_list) else f"level_{j}"
                levels.append((label, p['lab']))
            mapping[analyte] = levels

        if visualize:
            annotated = img.copy()
            for idx, (_, plist) in enumerate(ordered_rows):
                analyte = config.ANALYTE_ORDER[idx] if idx < len(config.ANALYTE_ORDER) else f"custom_{idx}"
                plist_sorted = sorted(plist, key=lambda p: p['bbox'][0])
                levels_list = config.ANALYTE_LEVEL_LABELS.get(analyte, [])
                for j, p in enumerate(plist_sorted):
                    x, y, w, h = p['bbox']
                    cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    label = levels_list[j] if j < len(levels_list) else f"level_{j}"
                    cv2.putText(annotated, f"{analyte}: {label}", (x, y-10 if y>20 else y+h+15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = config.ANNOTATED_CHART_TEMPLATE.format(timestamp=timestamp)
            cv2.imwrite(save_path, annotated)
            print(f"Annotated reference chart saved: {save_path}")

        return mapping
    except Exception as e:
        print("Clustering failed, using fallback split:", e)
        mapping = {}
        N = len(config.ANALYTE_ORDER)
        per_row = max(1, len(patches)//N)
        for i, analyte in enumerate(config.ANALYTE_ORDER):
            slice_patches = patches[i*per_row:(i+1)*per_row]
            levels_list = config.ANALYTE_LEVEL_LABELS.get(analyte, [])
            levels = [(levels_list[j] if j < len(levels_list) else f"level_{j}", p['lab']) for j, p in enumerate(slice_patches)]
            mapping[analyte] = levels
        return mapping