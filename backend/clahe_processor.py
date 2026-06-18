import cv2
import numpy as np
from PIL import Image


def apply_clahe_rgb(pil_img):

    img = np.array(
        pil_img.convert("RGB")
    )

    green = img[:, :, 1]

    green_denoised = cv2.medianBlur(
        green,
        3
    )

    clahe = cv2.createCLAHE(
        clipLimit=3.0,
        tileGridSize=(8, 8)
    )

    green_clahe = clahe.apply(
        green_denoised
    )

    blur = cv2.GaussianBlur(
        green_clahe,
        (0, 0),
        sigmaX=1.0
    )

    green_sharp = cv2.addWeighted(
        green_clahe,
        1.5,
        blur,
        -0.5,
        0
    )

    green_sharp = np.clip(
        green_sharp,
        0,
        255
    ).astype(np.uint8)

    enhanced_rgb = cv2.cvtColor(
        green_sharp,
        cv2.COLOR_GRAY2RGB
    )

    return Image.fromarray(
        enhanced_rgb
    )