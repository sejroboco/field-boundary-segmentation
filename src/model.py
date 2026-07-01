"""
Architecture U-Net pour la segmentation de parcelles agricoles.

Deux options :
1. UNet : implémentation "from scratch" (baseline pédagogique)
2. get_pretrained_unet : U-Net avec backbone ResNet34 pré-entraîné (via
   segmentation-models-pytorch), à utiliser pour améliorer les performances
   après la baseline.
"""
import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Bloc de convolution double : (Conv2d -> BatchNorm -> ReLU) x 2."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    """U-Net simple pour segmentation binaire (Ronneberger et al., 2015)."""

    def __init__(self, in_channels: int = 4, num_classes: int = 1, features=(64, 128, 256, 512)):
        super().__init__()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Chemin descendant (encoder)
        current_channels = in_channels
        for feature in features:
            self.downs.append(DoubleConv(current_channels, feature))
            current_channels = feature

        # Bottleneck
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        # Chemin montant (decoder)
        for feature in reversed(features):
            self.ups.append(
                nn.ConvTranspose2d(feature * 2, feature, kernel_size=2, stride=2)
            )
            self.ups.append(DoubleConv(feature * 2, feature))

        self.final_conv = nn.Conv2d(features[0], num_classes, kernel_size=1)

    def forward(self, x):
        skip_connections = []

        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]

        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)  # ConvTranspose (upsampling)
            skip_connection = skip_connections[idx // 2]

            if x.shape != skip_connection.shape:
                x = nn.functional.interpolate(x, size=skip_connection.shape[2:])

            concat = torch.cat((skip_connection, x), dim=1)
            x = self.ups[idx + 1](concat)  # DoubleConv

        return self.final_conv(x)


def get_pretrained_unet(in_channels: int = 4, num_classes: int = 1):
    """
    U-Net avec backbone ResNet34 pré-entraîné (ImageNet), via segmentation-models-pytorch.
    À utiliser après la baseline pour améliorer les performances.

    NOTE : ResNet34 attend normalement 3 canaux (RGB). Pour utiliser 4 canaux (avec NIR),
    on adapte la première couche convolutionnelle.
    """
    import segmentation_models_pytorch as smp

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=in_channels,
        classes=num_classes,
    )
    return model


if __name__ == "__main__":
    # Test rapide de l'architecture
    model = UNet(in_channels=4, num_classes=1)
    x = torch.randn(2, 4, 256, 256)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    assert out.shape == (2, 1, 256, 256), "La forme de sortie ne correspond pas !"
    print("✅ Architecture U-Net validée.")
