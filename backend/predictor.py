import torch
import torchvision.transforms as T
import numpy as np
from PIL import Image
from backend.eigencam import (
    ActivationCapture,
    eigen_cam,
    overlay_cam
)
from backend.clahe_processor import apply_clahe_rgb
from backend.model_loader import ModelLoader
imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std = [0.229, 0.224, 0.225]

class Predictor:

    def __init__(self, model_path):

        self.loader = ModelLoader(
            model_path
        )

        self.model = self.loader.model

        self.device = self.loader.device

        self.swin_target_layer = (
            self.model
            .swin_backbone
            .layers[-2]
            .blocks[-1]
            .norm1
        )

        self.cnn_target_layer = (
            self.model
            .cnn_backbone
            .features
            .denseblock4
        )

        image_size = self.loader.cfg[
            "image_size"
        ]

        self.transform = T.Compose([
            T.Resize(
                (image_size, image_size)
            ),
            T.ToTensor(),
            T.Normalize(
                mean=imagenet_mean,
                std=imagenet_std
            )
        ])

    def predict_with_cam(
            self,
            image_path
    ):

        image = Image.open(
            image_path
        ).convert("RGB")

        clahe_image = apply_clahe_rgb(
            image
        )

        rgb_original = np.array(
            image.resize(
                (
                    self.loader.cfg["image_size"],
                    self.loader.cfg["image_size"]
                )
            )
        )

        rgb_clahe = np.array(
            clahe_image.resize(
                (
                    self.loader.cfg["image_size"],
                    self.loader.cfg["image_size"]
                )
            )
        )

        clahe_tensor = self.transform(
            clahe_image
        ).unsqueeze(0).to(
            self.device
        )

        swin_hook = ActivationCapture(
            self.swin_target_layer
        )

        cnn_hook = ActivationCapture(
            self.cnn_target_layer
        )

        try:

            with torch.no_grad():

                logits, attn = self.model(
                    clahe_tensor,
                    clahe_tensor,
                    return_attention=True
                )

                probs = torch.softmax(
                    logits,
                    dim=1
                )[0]

            pred_idx = int(
                torch.argmax(probs)
            )

            prediction = (
                self.loader.idx_to_class[
                    pred_idx
                ]
            )

            confidence = float(
                probs[pred_idx]
            )

            swin_cam = eigen_cam(
                swin_hook.activation,
                self.loader.cfg[
                    "image_size"
                ]
            )

            cnn_cam = eigen_cam(
                cnn_hook.activation,
                self.loader.cfg[
                    "image_size"
                ]
            )

            swin_overlay = overlay_cam(
                rgb_clahe,
                swin_cam
            )

            cnn_overlay = overlay_cam(
                rgb_clahe,
                cnn_cam
            )

        finally:

            swin_hook.close()
            cnn_hook.close()

        return {

            "prediction": prediction,

            "confidence": confidence,

            "probabilities": probs.cpu().numpy(),

            "alpha": float(
                attn["alpha"][0]
            ),

            "beta": float(
                attn["beta"][0]
            ),

            "original": rgb_original,

            "clahe": rgb_clahe,

            "swin_cam": swin_cam,

            "cnn_cam": cnn_cam,

            "swin_overlay": swin_overlay,

            "cnn_overlay": cnn_overlay
        }

    def predict_single(
        self,
        image_path
    ):

        image = Image.open(
            image_path
        ).convert("RGB")

        clahe_image = apply_clahe_rgb(
            image
        )

        original_tensor = self.transform(
            image
        ).unsqueeze(0)

        clahe_tensor = self.transform(
            clahe_image
        ).unsqueeze(0)

        original_tensor = original_tensor.to(
            self.device
        )

        clahe_tensor = clahe_tensor.to(
            self.device
        )

        with torch.no_grad():

            logits = self.model(
                clahe_tensor,
                clahe_tensor
            )

            probs = torch.softmax(
                logits,
                dim=1
            )

        probs = probs.squeeze().cpu()

        pred_idx = int(
            torch.argmax(probs)
        )

        pred_class = self.loader.idx_to_class[
            pred_idx
        ]

        confidence = float(
            probs[pred_idx]
        )

        return {
            "class": pred_class,
            "confidence": confidence,
            "probabilities": probs.numpy()
        }

    def predict_instance(self, image_paths):

        if len(image_paths) == 0:
            raise ValueError(
                "No images supplied."
            )

        if len(image_paths) > 20:
            raise ValueError(
                "Maximum 20 images allowed per instance."
            )

        all_probs = []

        best_confidence = -1

        best_image = None

        for image_path in image_paths:

            result = self.predict_single(
                image_path
            )

            all_probs.append(
                result["probabilities"]
            )

            if result["confidence"] > best_confidence:
                best_confidence = result[
                    "confidence"
                ]

                best_image = image_path

        mean_probs = np.mean(
            all_probs,
            axis=0
        )

        pred_idx = int(
            np.argmax(mean_probs)
        )

        prediction = self.loader.idx_to_class[
            pred_idx
        ]

        confidence = float(
            mean_probs[pred_idx]
        )

        return {

            "prediction": prediction,

            "confidence": confidence,

            "probabilities": mean_probs,

            "representative_image": best_image,

            "num_images": len(
                image_paths
            )
        }