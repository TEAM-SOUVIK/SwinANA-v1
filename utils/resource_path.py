# utils/resource_path.py

import os
import sys

def resource_path(relative_path):

    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")

    return os.path.join(
        base_path,
        relative_path
    )

from utils.resource_path import resource_path

model_path = resource_path(
    "models/best_val_swinana_fam.pt"
)