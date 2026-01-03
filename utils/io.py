import os
from datetime import datetime
import config

def ensure_output_folder():
    """Creates the output folder if it doesn't exist."""
    os.makedirs(config.OUTPUT_FOLDER, exist_ok=True)

def get_timestamp():
    """Returns formatted timestamp string."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")