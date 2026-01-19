import os

# --- 1. SERVER DIRECTORY SETUP ---
# This is the directory where server/config.py lives
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# This is the parent directory (where model/, runs/, calibration/ live)
PARENT_DIR = os.path.dirname(BASE_DIR)

# --- 2. SERVER & DATABASE SETTINGS ---
DB_NAME = "urinalysis.db"
DB_PATH = os.path.join(BASE_DIR, DB_NAME)

UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

HOST = '0.0.0.0'
PORT = 5000

# --- 3. AI ENGINE SETTINGS (Required by pi_adapter) ---

# Paths (Pointed to PARENT_DIR because that's where these files physically are)
YOLO_MODEL_PATH = os.path.join(PARENT_DIR, "runs/detect/train/weights/best.pt")
CALIBRATION_IMAGE_PATH = os.path.join(PARENT_DIR, "reference_chart2.png")
OUTPUT_FOLDER = os.path.join(PARENT_DIR, "final_output")

# Labels
REF_LABEL = "Reference_Chart"
STRIP_LABEL = "Urine Dipstick Test Strip"

# Thresholds
MAX_MATCH_DISTANCE = 20.0  # Threshold for high confidence match
LOW_CONF_DISTANCE = 30.0   # Threshold for "Low Confidence" match
PAD_MIN_AREA = 350

# --- 4. ANALYTE DEFINITIONS ---

ANALYTE_ORDER = [
    "Leukocytes", "Nitrites", "Urobilinogen", "Protein", "pH",
    "Blood", "SpecificGravity", "Ketone", "Bilirubin", "Glucose"
]

ANALYTE_DEFINITIONS = {
    "Leukocytes": {
        "labels": ["Negative", "Trace", "Small", "Moderate", "Large"],
        "logic": "discrete"
    },
    "Nitrites": {
        "labels": ["Negative", "Positive (Light Pink)", "Positive (Medium Pink)", "Positive (Deep Pink)"],
        "logic": "binary_any",
        "neg_indices": [0],
        "pos_indices": [1, 2, 3] 
    },
    "Urobilinogen": {
        "labels": ["Normal (3.2)", "Normal (16)", "32", "64", "128"],
        "logic": "range_normal",
        "normal_indices": [0, 1]
    },
    "Protein": {
        "labels": ["Negative", "Trace", "0.3 (+)", "1 (++)", "3 (+++)", "=20 (++++)"],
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
        "labels": ["Negative (1)", "Negative (2)", "Small", "Moderate", "Large"],
        "logic": "grouped_negative",
        "neg_indices": [0, 1]
    },
    "Glucose": {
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
