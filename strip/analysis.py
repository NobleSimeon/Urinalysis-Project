from utils.color import ciede2000
import config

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

        if dist <= config.MAX_MATCH_DISTANCE:
            conf = max(0.6, 1.0 - dist/(config.MAX_MATCH_DISTANCE*1.6))
        elif dist <= config.LOW_CONF_DISTANCE:
            conf = 0.35
        else:
            conf = 0.08

        confidences[analyte] = conf
        result_dict[analyte] = lbl

        if level_num == 0:
            continue

        diag_text = config.DIAGNOSIS_TEXT.get(analyte, f"{analyte} abnormal")
        severity = f" ({lbl})" if not lbl.startswith("level_") else ""
        diagnoses.append(f"{analyte}: {diag_text}{severity} [conf:{conf:.2f}]")

    return diagnoses, confidences, result_dict