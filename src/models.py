import torch
import torch.nn as nn
import torchvision.models as models


class DenseNet121Model(nn.Module):
    """DenseNet-121 adapted for single-channel (grayscale) multi-label classification."""

    def __init__(self, num_classes=14):
        super().__init__()
        self.densenet = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)

        original_conv0 = self.densenet.features.conv0
        self.densenet.features.conv0 = nn.Conv2d(
            1, original_conv0.out_channels,
            kernel_size=original_conv0.kernel_size,
            stride=original_conv0.stride,
            padding=original_conv0.padding,
            bias=False,
        )
        with torch.no_grad():
            self.densenet.features.conv0.weight.copy_(
                original_conv0.weight.mean(dim=1, keepdim=True)
            )

        num_ftrs = self.densenet.classifier.in_features
        self.densenet.classifier = nn.Linear(num_ftrs, num_classes)

    def forward(self, x):
        return self.densenet(x)


class EfficientNetB4Model(nn.Module):
    """EfficientNet-B4 adapted for single-channel (grayscale) multi-label classification."""

    def __init__(self, num_classes=14):
        super().__init__()
        self.efficientnet = models.efficientnet_b4(weights=models.EfficientNet_B4_Weights.DEFAULT)

        original_conv = self.efficientnet.features[0][0]
        self.efficientnet.features[0][0] = nn.Conv2d(
            1, original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=False,
        )
        with torch.no_grad():
            self.efficientnet.features[0][0].weight.copy_(
                original_conv.weight.mean(dim=1, keepdim=True)
            )

        num_ftrs = self.efficientnet.classifier[1].in_features
        self.efficientnet.classifier[1] = nn.Linear(num_ftrs, num_classes)

    def forward(self, x):
        return self.efficientnet(x)


class EfficientNetB6Model(nn.Module):
    """EfficientNet-B6 adapted for single-channel (grayscale) multi-label classification."""

    def __init__(self, num_classes=14):
        super().__init__()
        self.efficientnet = models.efficientnet_b6(weights=models.EfficientNet_B6_Weights.DEFAULT)

        original_conv = self.efficientnet.features[0][0]
        self.efficientnet.features[0][0] = nn.Conv2d(
            1, original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=False,
        )
        with torch.no_grad():
            self.efficientnet.features[0][0].weight.copy_(
                original_conv.weight.mean(dim=1, keepdim=True)
            )

        num_ftrs = self.efficientnet.classifier[1].in_features
        self.efficientnet.classifier[1] = nn.Linear(num_ftrs, num_classes)

    def forward(self, x):
        return self.efficientnet(x)


class SwinTransformerTinyModel(nn.Module):
    """Swin Transformer Tiny adapted for single-channel (grayscale) multi-label classification."""

    def __init__(self, num_classes=14):
        super().__init__()
        self.swin = models.swin_t(weights=models.Swin_T_Weights.DEFAULT)

        original_patch_embed = self.swin.features[0][0]
        self.swin.features[0][0] = nn.Conv2d(
            1, original_patch_embed.out_channels,
            kernel_size=original_patch_embed.kernel_size,
            stride=original_patch_embed.stride,
            padding=original_patch_embed.padding,
            bias=False,
        )
        with torch.no_grad():
            self.swin.features[0][0].weight.copy_(
                original_patch_embed.weight.mean(dim=1, keepdim=True)
            )

        num_ftrs = self.swin.head.in_features
        self.swin.head = nn.Linear(num_ftrs, num_classes)

    def forward(self, x):
        return self.swin(x)


MODEL_REGISTRY = {
    "densenet121": DenseNet121Model,
    "efficientnet_b4": EfficientNetB4Model,
    "efficientnet_b6": EfficientNetB6Model,
    "swin_tiny": SwinTransformerTinyModel,
}

INPUT_SIZES = {
    "densenet121": 384,
    "efficientnet_b4": 384,
    "efficientnet_b6": 528,
    "swin_tiny": 224,
}


def build_model(name: str, num_classes: int = 14) -> nn.Module:
    """Instantiate a model by name.

    Args:
        name: One of 'densenet121', 'efficientnet_b4', 'efficientnet_b6', 'swin_tiny'.
        num_classes: Number of output classes.

    Returns:
        Initialised model.
    """
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](num_classes=num_classes)
