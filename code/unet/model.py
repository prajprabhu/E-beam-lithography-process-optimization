"""U-Net (architecture of the original UNET notebook), used as a surrogate of the full lithography process.

Input (10 channels): the dose map as an RGB image plus one constant channel per
process parameter (encoding.py). Output (1 channel): logit of the soft
developed map. `DoseProcessUNet` wraps the encoding and the U-Net so that the
model takes (dose map, process vector) directly and stays differentiable with
respect to both.

The architecture is unchanged from the notebook: four down-sampling stages
(64-128-256-512), a 1024-channel bottleneck and four up-sampling stages with
skip connections. Input height and width must be divisible by 16; the
80 x 80 TwinLitho grid gives 80 -> 40 -> 20 -> 10 -> 5 at the bottleneck.
"""
import torch
import torch.nn as nn

from unet.encoding import make_unet_input


class DoubleConv(nn.Module):
    """Two 3x3 convolutions, each followed by ReLU (spatial size preserved)."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv_op = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv_op(x)


class DownSample(nn.Module):
    """Encoder stage: DoubleConv (kept for the skip connection), then 2x2 max-pool."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        down = self.conv(x)
        return down, self.pool(down)


class UpSample(nn.Module):
    """Decoder stage: 2x transposed-conv upsampling, concat skip, DoubleConv."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        return self.conv(torch.cat([x1, x2], 1))


class UNet(nn.Module):
    """U-Net mapping (B, in_channels, H, W) -> (B, num_classes, H, W) logits."""

    def __init__(self, in_channels=3, num_classes=1):
        super().__init__()
        self.down_convolution_1 = DownSample(in_channels, 64)
        self.down_convolution_2 = DownSample(64, 128)
        self.down_convolution_3 = DownSample(128, 256)
        self.down_convolution_4 = DownSample(256, 512)

        self.bottle_neck = DoubleConv(512, 1024)

        self.up_convolution_1 = UpSample(1024, 512)
        self.up_convolution_2 = UpSample(512, 256)
        self.up_convolution_3 = UpSample(256, 128)
        self.up_convolution_4 = UpSample(128, 64)

        self.out = nn.Conv2d(in_channels=64, out_channels=num_classes, kernel_size=1)

    def forward(self, x):
        if x.shape[-1] % 16 or x.shape[-2] % 16:
            raise ValueError(f'U-Net input H, W must be divisible by 16, got {tuple(x.shape[-2:])}')
        down_1, p1 = self.down_convolution_1(x)
        down_2, p2 = self.down_convolution_2(p1)
        down_3, p3 = self.down_convolution_3(p2)
        down_4, p4 = self.down_convolution_4(p3)

        b = self.bottle_neck(p4)

        up_1 = self.up_convolution_1(b, down_4)
        up_2 = self.up_convolution_2(up_1, down_3)
        up_3 = self.up_convolution_3(up_2, down_2)
        up_4 = self.up_convolution_4(up_3, down_1)
        return self.out(up_4)


class DoseProcessUNet(nn.Module):
    """(dose maps (B, H, W), process vectors (B, 7)) -> soft-map logits (B, 1, H, W)."""

    def __init__(self, in_channels, num_classes=1):
        super().__init__()
        self.unet = UNet(in_channels, num_classes)

    def forward(self, dose, process):
        return self.unet(make_unet_input(dose, process))


def load_unet(checkpoint_path=None, device=None):
    """Rebuild the surrogate from a checkpoint written by unet/train.py; returns (model, checkpoint).

    Defaults: code/unet/checkpoints/unet_best.pth, on the GPU if one is available."""
    if checkpoint_path is None:
        from unet.config import DEFAULT_CHECKPOINT
        checkpoint_path = DEFAULT_CHECKPOINT
    if device is None:
        from twinlitho.batch import default_device
        device = default_device()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = DoseProcessUNet(ckpt['in_channels'], ckpt['num_classes']).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    return model, ckpt
