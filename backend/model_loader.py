import torch

from backend.swinana_model import SwinANA


class ModelLoader:

    def __init__(self, model_path):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        print(f"Loading checkpoint: {model_path}")

        checkpoint = torch.load(
            model_path,
            map_location=self.device
        )

        self.class_to_idx = checkpoint["class_to_idx"]

        self.idx_to_class = {
            int(k): v
            for k, v in checkpoint["idx_to_class"].items()
        }

        self.cfg = checkpoint["cfg"]

        self.model = SwinANA(
            num_classes=len(self.idx_to_class),
            image_size=self.cfg["image_size"],
            embedding_dim=self.cfg["embedding_dim"],
            dropout=self.cfg["dropout"],
            pretrained=False
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.to(self.device)

        self.model.eval()

        self.class_names = [
            self.idx_to_class[i]
            for i in sorted(self.idx_to_class.keys())
        ]

        print("Model loaded successfully.")
        print(f"Device: {self.device}")
        print(f"Classes: {self.class_names}")