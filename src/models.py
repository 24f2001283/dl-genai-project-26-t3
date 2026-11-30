"""Model 1 (U-Net from scratch) and Models 2/3 (smp U-Net with a pretrained encoder and a presence head)."""
import segmentation_models_pytorch as smp
import torch
from torch import nn
from torch.nn import functional as F

from config import CLASSES


class DoubleConv(nn.Module):
    """(3x3 conv -> BatchNorm -> ReLU) x 2; keeps H and W."""

    def __init__(self, cin, cout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    """Model 1: 4 down / 4 up stages, random initialisation (7.76 M parameters with base 32)."""

    def __init__(self, in_channels=1, n_classes=len(CLASSES), base=32):
        super().__init__()
        ch = [base, base * 2, base * 4, base * 8, base * 16]            # 32, 64, 128, 256, 512
        self.inc = DoubleConv(in_channels, ch[0])
        self.pool = nn.MaxPool2d(2)
        self.downs = nn.ModuleList([DoubleConv(ch[i], ch[i + 1]) for i in range(4)])
        self.ups = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(4))])
        self.decs = nn.ModuleList([DoubleConv(ch[i] * 2, ch[i]) for i in reversed(range(4))])
        self.head = nn.Conv2d(ch[0], n_classes, 1)

    def forward(self, x):                                                 # [B, 1, 128, 800]
        skips = [self.inc(x)]                                             # [B, 32, 128, 800]
        for down in self.downs:
            skips.append(down(self.pool(skips[-1])))                      # ... -> [B, 512, 8, 50]
        x = skips.pop()
        for up, dec in zip(self.ups, self.decs):
            x = dec(torch.cat([up(x), skips.pop()], dim=1))               # upsample, join the skip connection
        return self.head(x)                                               # [B, 4, 128, 800] logits


DECODERS = {"unet": smp.Unet, "fpn": smp.FPN, "unetplusplus": smp.UnetPlusPlus}


class ScaledInput(nn.Module):
    """Runs the network on an enlarged copy of the strip and shrinks the mask logits back to the original size.

    The encoder reduces the size 32 times, so a 128-pixel-high strip is only 4 cells high at the bottom of the U-Net
    and a 50-pixel defect covers less than one cell. Enlarging the input gives small defects more cells.
    Output shapes are unchanged: (mask logits [B, 4, H, W], presence logits [B, 4]).
    """

    def __init__(self, net: nn.Module, scale=(2, 1)):
        super().__init__()
        self.net, self.scale = net, tuple(float(s) for s in scale)

    def forward(self, x):
        size = x.shape[-2:]
        seg, cls = self.net(F.interpolate(x, scale_factor=self.scale, mode="bilinear", align_corners=False))
        return F.interpolate(seg, size=size, mode="bilinear", align_corners=False), cls


def build_model(name: str, pretrained: bool = True, decoder: str = "unet", scale=(1, 1)) -> nn.Module:
    """'scratch' -> UNet; any smp encoder name (e.g. 'resnet34', 'efficientnet-b3') -> smp decoder with an
    image-level presence head, optionally wrapped in ScaledInput.

    The smp models return (mask logits [B, 4, H, W], presence logits [B, 4]).
    The defaults (decoder 'unet', scale (1, 1)) build exactly Models 2 and 3, so their saved weights still load.
    """
    if name == "scratch":
        return UNet()
    net = DECODERS[decoder](encoder_name=name, encoder_weights="imagenet" if pretrained else None, in_channels=1,
                            classes=len(CLASSES), activation=None, aux_params={"classes": len(CLASSES), "dropout": 0.2})
    return net if tuple(scale) == (1, 1) else ScaledInput(net, scale)


def split_output(out):
    """Uniform (mask logits, presence logits or None) for both model types."""
    return out if isinstance(out, tuple) else (out, None)
