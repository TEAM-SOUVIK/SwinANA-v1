from backend.predictor import Predictor

predictor = Predictor(
    "models/best_val_swinana_fam.pt"
)

images = [

    r"img1.jpg",
    r"img2.jpg",
    r"img3.jpg"

]

result = predictor.predict_instance(
    images
)

print(result)