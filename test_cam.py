from backend.predictor import Predictor
from PIL import Image

predictor = Predictor(
    "models/best_val_swinana_fam.pt"
)

result = predictor.predict_with_cam(
    r"img1.jpg"
)

Image.fromarray(
    result["clahe"]
).save(
    "clahe_output.png"
)

Image.fromarray(
    result["swin_overlay"]
).save(
    "swin_overlay.png"
)

Image.fromarray(
    result["cnn_overlay"]
).save(
    "cnn_overlay.png"
)

print("Saved.")