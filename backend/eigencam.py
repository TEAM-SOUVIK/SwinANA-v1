import cv2
import torch
import numpy as np


class ActivationCapture:

    def __init__(self, module):

        self.activation = None

        self.handle = module.register_forward_hook(
            self.hook
        )

    def hook(
        self,
        module,
        inputs,
        output
    ):

        if isinstance(
            output,
            (tuple, list)
        ):
            output = output[0]

        self.activation = output.detach()

    def close(self):

        self.handle.remove()


def activation_to_chw(
        activation
):

    x = activation.detach().float().cpu()

    if x.ndim == 4:

        x = x[0]

        if (
            x.shape[-1] >= 32
            and x.shape[0] < 64
        ):
            x = x.permute(
                2,
                0,
                1
            )

        return x

    if x.ndim == 3:

        x = x[0]

        tokens, channels = x.shape

        side = int(
            np.sqrt(tokens)
        )

        x = x.reshape(
            side,
            side,
            channels
        )

        x = x.permute(
            2,
            0,
            1
        )

        return x

    raise ValueError(
        f"Unsupported activation shape: "
        f"{activation.shape}"
    )


def eigen_cam(
        activation,
        output_size=224
):

    feat = activation_to_chw(
        activation
    )

    channels, h, w = feat.shape

    matrix = feat.reshape(
        channels,
        h * w
    ).T

    matrix = matrix - matrix.mean(
        dim=0,
        keepdim=True
    )

    _, _, vh = torch.linalg.svd(
        matrix,
        full_matrices=False
    )

    cam = (
        matrix @ vh[0]
    ).reshape(h, w)

    if cam.mean() < 0:
        cam = -cam

    cam = torch.relu(cam)

    cam = cam.numpy()

    cam -= cam.min()

    cam /= (
        cam.max() + 1e-8
    )

    cam = cv2.resize(
        cam,
        (
            output_size,
            output_size
        )
    )

    return cam


def overlay_cam(
        rgb_image,
        cam,
        alpha=0.35
):

    heatmap = cv2.applyColorMap(
        np.uint8(cam * 255),
        cv2.COLORMAP_TURBO
    )

    heatmap = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB
    )

    overlay = (
        (1 - alpha) * rgb_image
        + alpha * heatmap
    )

    overlay = np.clip(
        overlay,
        0,
        255
    ).astype(np.uint8)

    return overlay