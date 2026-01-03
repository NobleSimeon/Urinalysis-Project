import numpy as np
from utils.color import ciede2000
import config

# --- 1. COLOR MATCHING HELPERS ---

def get_min_distance_to_group(lab_vec, reference_levels, indices):
    """Returns the minimum distance from the sample to any block in the specified indices."""
    min_d = float('inf')
    closest_lbl = None
    valid_refs = [reference_levels[i] for i in indices if i < len(reference_levels)]
    
    for lbl, lab_ref in valid_refs:
        d = ciede2000(lab_vec, lab_ref)
        if d < min_d:
            min_d = d
            closest_lbl = lbl
    return min_d, closest_lbl

def analyze_analyte_color(analyte_name, lab_vec, reference_levels):
    definition = config.ANALYTE_DEFINITIONS.get(analyte_name, {"logic": "discrete"})
    logic_type = definition.get("logic", "discrete")
    
    # Logic: Binary Any (e.g., Nitrite)
    if logic_type == "binary_any":
        neg_indices = definition.get("neg_indices", [0])
        pos_indices = definition.get("pos_indices", [])
        d_neg, lbl_neg = get_min_distance_to_group(lab_vec, reference_levels, neg_indices)
        d_pos, lbl_pos = get_min_distance_to_group(lab_vec, reference_levels, pos_indices)
        if d_pos < d_neg: return lbl_pos, d_pos, "Positive"
        else: return lbl_neg, d_neg, "Negative"

    # Logic: Grouped Negative (e.g., Bilirubin)
    elif logic_type == "grouped_negative":
        neg_indices = definition.get("neg_indices", [])
        all_indices = range(len(reference_levels))
        pos_indices = [i for i in all_indices if i not in neg_indices]
        d_neg, lbl_neg = get_min_distance_to_group(lab_vec, reference_levels, neg_indices)
        d_pos, lbl_pos = get_min_distance_to_group(lab_vec, reference_levels, pos_indices)
        if d_neg < d_pos: return lbl_neg, d_neg, "Negative"
        else: return lbl_pos, d_pos, "Abnormal"

    # Logic: Range Normal (e.g., Urobilinogen)
    elif logic_type == "range_normal":
        normal_indices = definition.get("normal_indices", [0, 1])
        all_indices = range(len(reference_levels))
        abnormal_indices = [i for i in all_indices if i not in normal_indices]
        d_norm, lbl_norm = get_min_distance_to_group(lab_vec, reference_levels, normal_indices)
        d_abnorm, lbl_abnorm = get_min_distance_to_group(lab_vec, reference_levels, abnormal_indices)
        if d_norm <= d_abnorm: return lbl_norm, d_norm, "Normal"
        else: return lbl_abnorm, d_abnorm, "Abnormal"

    # Logic: Discrete (Standard)
    else:
        best_d = float('inf')
        best_lbl = None
        for lbl, lab_ref in reference_levels:
            d = ciede2000(lab_vec, lab_ref)
            if d < best_d:
                best_d = d
                best_lbl = lbl
        status = "Normal" if "Negative" in best_lbl or "Normal" in best_lbl else "Abnormal"
        return best_lbl, best_d, status

# --- 2. DIAGNOSTIC ENGINE ---

def parse_severity(val_str):
    """Parses a value string into a standardized severity score (0-4)."""
    val_str = str(val_str).lower()
    if "negative" in val_str or "normal" in val_str or "non-hemolyzed" in val_str: return 0
    if "trace" in val_str: return 0.5
    if "small" in val_str or "(+)" in val_str or "1+" in val_str: return 1
    if "moderate" in val_str or "(++)" in val_str or "2+" in val_str: return 2
    if "large" in val_str or "(+++)" in val_str or "3+" in val_str: return 3
    if "(++++)" in val_str or "4+" in val_str or ">=" in val_str: return 4
    return 1 # Default to positive if unparseable

def generate_clinical_summary(results):
    """Deep Differential Diagnosis Logic."""
    findings_med = []
    findings_lay = []
    recommendations = []

    # Parse presence
    has_leuko = parse_severity(results.get("Leukocytes", "")) > 0
    has_nitrite = "Positive" in results.get("Nitrites", "") or "Pink" in results.get("Nitrites", "")
    has_blood = parse_severity(results.get("Blood", "")) > 0
    has_ketone = parse_severity(results.get("Ketone", "")) > 0
    has_glucose = parse_severity(results.get("Glucose", "")) > 0
    has_bilirubin = parse_severity(results.get("Bilirubin", "")) > 0
    try: ph = float(results.get("pH", "6.0"))
    except: ph = 6.0
    try: sg = float(results.get("SpecificGravity", "1.015"))
    except: sg = 1.015
    uro_str = results.get("Urobilinogen", "Normal")
    is_uro_elevated = "32" in uro_str or "64" in uro_str or "128" in uro_str

    # --- Differential Diagnosis ---

    # UTI
    if has_nitrite and has_leuko:
        findings_med.append("Positive Nitrites/Leukocytes: High probability of bacterial UTI")
        findings_lay.append("strong signs of a bacterial urinary tract infection")
        recommendations.append("Urine culture/sensitivity")
    elif has_nitrite and not has_leuko:
        findings_med.append("Positive Nitrites (isolated): Probable early bacteriuria")
        findings_lay.append("signs of bacteria in the urine")
        recommendations.append("Confirm with repeat sample")
    elif has_leuko and not has_nitrite:
        findings_med.append("Sterile Pyuria: Possible non-bacterial UTI, inflammation, or STI")
        findings_lay.append("inflammation in the urinary tract")
    
    # Kidney
    prot_score = parse_severity(results.get("Protein", ""))
    if prot_score >= 3:
        findings_med.append("Nephrotic range Proteinuria: Suspicion of glomerular damage")
        findings_lay.append("very high protein suggesting kidney filter damage")
        recommendations.append("24hr urine protein/Renal biopsy consult")
    elif prot_score >= 1 and has_blood:
        findings_med.append("Proteinuria with Hematuria: Suspicion of Glomerulonephritis")
        findings_lay.append("signs of kidney inflammation")
        recommendations.append("Renal function panel")
    
    # Stones
    if has_blood and ph < 5.5 and not has_leuko:
        findings_med.append("Hematuria/Acidic pH: Risk of Uric Acid Lithiasis")
        findings_lay.append("blood with acidic urine (possible kidney stones)")
    
    # Metabolic (Diabetes)
    if has_glucose and has_ketone:
        findings_med.append("Glucosuria with Ketonuria: High risk of DKA")
        findings_lay.append("CRITICAL: High sugar and ketones (medical emergency)")
        recommendations.append("IMMEDIATE ER evaluation")
    elif has_glucose:
        findings_med.append("Glucosuria: Suspected Diabetes Mellitus")
        findings_lay.append("sugar in the urine (potential diabetes)")
        recommendations.append("Fasting Glucose/HbA1c")
    elif has_ketone:
        findings_med.append("Ketonuria: Suggests starvation, fasting, or keto diet")
        findings_lay.append("ketones present (fasting/diet/dehydration)")

    # Liver
    if has_bilirubin and not is_uro_elevated:
        findings_med.append("Bilirubinuria: Suspicion of Biliary Obstruction")
        findings_lay.append("signs suggesting bile duct blockage")
        recommendations.append("Liver enzymes/Ultrasound")
    elif is_uro_elevated and not has_bilirubin:
        findings_med.append("Elevated Urobilinogen: Suspicion of Hemolysis/Liver disease")
        findings_lay.append("signs of liver stress")
    elif has_bilirubin and is_uro_elevated:
        findings_med.append("Combined Bilirubin/Urobilinogen: Suspicion of Hepatitis")
        findings_lay.append("strong signs of liver inflammation")

    # Hydration
    if sg >= 1.030:
        findings_med.append("High SG: Dehydration detected")
        findings_lay.append("signs of dehydration")
        recommendations.append("Increase fluid intake")

    # Final Synthesis
    if not findings_med:
        return ("Normal urinalysis parameters.", "Results within normal range.")

    recommendations = list(set(recommendations))
    med_text = "Findings: " + "; ".join(findings_med) + "."
    lay_text = "Summary: " + "; ".join(findings_lay) + "."
    if recommendations:
        med_text += " Recommend: " + "; ".join(recommendations) + "."
        lay_text += " Action: Consult healthcare provider."

    return med_text, lay_text

def interpret_match_labels(match_results):
    diagnoses = []
    confidences = {}
    result_dict = {}
    
    for analyte, (lbl, dist, status) in match_results.items():
        result_dict[analyte] = lbl
        
        # Calculate Confidence
        if dist <= config.MAX_MATCH_DISTANCE:
            conf = max(0.6, 1.0 - dist/(config.MAX_MATCH_DISTANCE * 1.5))
        elif dist <= config.LOW_CONF_DISTANCE:
            conf = 0.35
        else:
            conf = 0.10
        confidences[analyte] = conf
        
        if status == "Abnormal" or status == "Positive":
            base_text = config.DIAGNOSIS_TEXT.get(analyte, "Abnormal value")
            diagnoses.append(f"{analyte}: {base_text} ({lbl})")

    # CALL THE NEW ENGINE
    med_summary, lay_summary = generate_clinical_summary(result_dict)
            
    return diagnoses, confidences, result_dict, med_summary, lay_summary