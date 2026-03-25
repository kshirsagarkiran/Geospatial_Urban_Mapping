import segmentation_models_pytorch as smp
import torch.nn as nn

class UNetPlusPlus(nn.Module):
    def __init__(self, n_classes=4, n_channels=3):
        super(UNetPlusPlus, self).__init__()
        self.model = smp.UnetPlusPlus(
            encoder_name="efficientnet-b4", 
            encoder_weights="imagenet", # <-- THE FIX: Pre-trained brain restored!
            in_channels=n_channels, 
            classes=n_classes,
            decoder_attention_type="scse"
        )
    def forward(self, x):
        return self.model(x)

class DeepLabV3Plus(nn.Module):
    def __init__(self, n_classes=4, n_channels=3):
        super(DeepLabV3Plus, self).__init__()
        self.model = smp.DeepLabV3Plus(
            encoder_name="efficientnet-b4",
            encoder_weights="imagenet", # <-- THE FIX
            in_channels=n_channels,
            classes=n_classes
        )
    def forward(self, x):
        return self.model(x)