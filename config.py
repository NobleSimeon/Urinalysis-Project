import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YOLO_MODEL_PATH = "runs/detect/train/weights/best.pt"
# Assuming the reference image is in the project root like the original script implied
CALIBRATION_IMAGE_PATH = os.path.join(BASE_DIR, "reference_chart2.png")

OUTPUT_FOLDER = os.path.join(BASE_DIR, "final_output")

# Templates
SEGMENTED_STRIP_TEMPLATE = os.path.join(OUTPUT_FOLDER, "segmented_strip_{timestamp}.png")
ANNOTATED_CHART_TEMPLATE = os.path.join(OUTPUT_FOLDER, "annotated_reference_chart_{timestamp}.png")
RESULT_JSON_TEMPLATE = os.path.join(OUTPUT_FOLDER, "comparison_result_{timestamp}.json")

# Labels
REF_LABEL = "Reference_Chart"
STRIP_LABEL = "Urine Dipstick Test Strip"

# Thresholds
MAX_MATCH_DISTANCE = 18.0
LOW_CONF_DISTANCE = 30.0
PAD_MIN_AREA = 350

# Diagnosis Data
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