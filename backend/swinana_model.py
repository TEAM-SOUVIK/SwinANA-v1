import torch
import torch.nn as nn
import timm


class FluorescenceAttentionModule(nn.Module):

    def __init__(self, embedding_dim, dropout=0.20):
        super().__init__()

        hidden_dim = max(64, embedding_dim // 2)

        self.attention_mlp = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2)
        )

    def forward(self, local_features, global_features):

        combined = torch.cat(
            [local_features, global_features],
            dim=1
        )

        weights = self.attention_mlp(combined)

        weights = torch.softmax(
            weights,
            dim=1
        )

        alpha = weights[:, 0:1]
        beta = weights[:, 1:2]

        return alpha, beta


class SwinANA(nn.Module):

    def __init__(
        self,
        num_classes,
        image_size=224,
        embedding_dim=512,
        dropout=0.30,
        cnn_backbone_name="densenet121",
        swin_backbone_name="swin_tiny_patch4_window7_224",
        pretrained=True
    ):
        super().__init__()

        self.image_size = image_size

        self.cnn_backbone = timm.create_model(
            cnn_backbone_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg"
        )

        self.swin_backbone = timm.create_model(
            swin_backbone_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg"
        )

        cnn_dim = self._infer_feature_dim(
            self.cnn_backbone
        )

        swin_dim = self._infer_feature_dim(
            self.swin_backbone
        )

        self.local_projection = nn.Sequential(
            nn.Linear(cnn_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )

        self.global_projection = nn.Sequential(
            nn.Linear(swin_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )

        self.fam = FluorescenceAttentionModule(
            embedding_dim=embedding_dim,
            dropout=dropout
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(
                embedding_dim,
                embedding_dim // 2
            ),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(
                embedding_dim // 2,
                num_classes
            )
        )

    def _infer_feature_dim(self, backbone):

        backbone.eval()

        with torch.no_grad():

            dummy = torch.zeros(
                1,
                3,
                self.image_size,
                self.image_size
            )

            out = backbone(dummy)

            if isinstance(out, (list, tuple)):
                out = out[-1]

            out = torch.flatten(
                out,
                1
            )

        return out.shape[1]

    def forward(
        self,
        original_img,
        clahe_img,
        return_attention=False
    ):

        local_raw = self.cnn_backbone(
            clahe_img
        )

        global_raw = self.swin_backbone(
            original_img
        )

        local_raw = torch.flatten(
            local_raw,
            1
        )

        global_raw = torch.flatten(
            global_raw,
            1
        )

        local_features = self.local_projection(
            local_raw
        )

        global_features = self.global_projection(
            global_raw
        )

        alpha, beta = self.fam(
            local_features,
            global_features
        )

        fused = (
            alpha * local_features
            + beta * global_features
        )

        logits = self.classifier(
            fused
        )

        if return_attention:

            return logits, {
                "alpha": alpha,
                "beta": beta,
                "local_features": local_features,
                "global_features": global_features,
                "fused_features": fused
            }

        return logits