import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YOLO_MODEL_PATH = "runs/detect/train/weights/best.pt"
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
MAX_MATCH_DISTANCE = 20.0  # Slightly increased for range matching, Threshold for high confidence match
LOW_CONF_DISTANCE = 30.0   # Threshold for "Low Confidence" match (MISSING VALUE RESTORED)
PAD_MIN_AREA = 350

ANALYTE_ORDER = [
    "Leukocytes", "Nitrites", "Urobilinogen", "Protein", "pH",
    "Blood", "SpecificGravity", "Ketone", "Bilirubin", "Glucose"
]

# LOGIC DEFINITIONS:
# "discrete": Standard closest match (e.g., pH, SG).
# "binary_any": If distance to ANY positive block is < distance to negative, it is Positive.
# "grouped_negative": Multiple blocks represent "Negative" (e.g., Bilirubin has 2 neg blocks).
# "range_normal": Specific blocks represent "Normal" (e.g., Urobilinogen).

ANALYTE_DEFINITIONS = {
    "Leukocytes": {
        "labels": ["Negative", "Trace", "Small", "Moderate", "Large"],
        "logic": "discrete"
    },
    "Nitrites": {
        # Chart has 1 Negative block, 2 Positive blocks (Pink shades)
        # Logic: If closer to ANY pink than white, it's Positive.
        "labels": ["Negative", "Positive (Light Pink)", "Positive (Medium Pink)", "Positive (Deep Pink)"],
        "logic": "binary_any",
        "neg_indices": [0],
        "pos_indices": [1, 2, 3] 
    },
    "Urobilinogen": {
        # Chart: Normal(3.2), Normal(16), 32, 64, 128
        "labels": ["Normal (3.2)", "Normal (16)", "32", "64", "128"],
        "logic": "range_normal",
        "normal_indices": [0, 1]
    },
    "Protein": {
        "labels": ["Negative", "Trace", "0.3 (+)", "1 (++)", "3 (+++)", "≥20 (++++)"],
        "logic": "discrete"
    },
    "pH": {
        "labels": ["3.0", "5.0", "6.0", "6.5", "7.0", "7.5", "8.0", "8.5"],
        "logic": "discrete"
    },
    "Blood": {
        "labels": ["Negative", "Non-Hemolyzed Trace", "Hemolyzed Trace", "Small", "Moderate", "Large"],
        "logic": "discrete"
    },
    "SpecificGravity": {
        "labels": ["1.000", "1.005", "1.010", "1.015", "1.020", "1.025", "1.030"],
        "logic": "discrete"
    },
    "Ketone": {
        "labels": ["Negative", "Trace", "Small", "Moderate", "Large (80)", "Large (160)"],
        "logic": "discrete"
    },
    "Bilirubin": {
        # Chart has 2 Negative blocks (Cream/Tan), 3 Positive blocks
        "labels": ["Negative (1)", "Negative (2)", "Small", "Moderate", "Large"],
        "logic": "grouped_negative",
        "neg_indices": [0, 1]
    },
    "Glucose": {
        # Chart has 2 Negative blocks (Cyan/Greenish), then Trace -> High
        "labels": ["Negative (1)", "Negative (2)", "Trace", "15", "30", "60", "110"],
        "logic": "grouped_negative",
        "neg_indices": [0, 1]
    }
}

DIAGNOSIS_TEXT = {
    "Leukocytes": "UTI / inflammation detected",
    "Nitrites": "Bacteriuria (UTI indicator)",
    "Urobilinogen": "Liver disease or hemolysis check",
    "Protein": "Proteinuria (kidney function check)",
    "pH": "pH level",
    "Blood": "Hematuria detected",
    "SpecificGravity": "Concentration check",
    "Ketone": "Ketones detected (metabolic check)",
    "Bilirubin": "Liver dysfunction check",
    "Glucose": "Glucosuria (diabetes check)"
}