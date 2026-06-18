from backend.model_loader import ModelLoader

loader = ModelLoader(
    "models/best_val_swinana_fam.pt"
)

print("\nClasses:\n")

for k, v in loader.idx_to_class.items():
    print(k, "->", v)