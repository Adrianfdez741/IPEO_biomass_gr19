"""Encoder-decoder networks for per-pixel biomass regression, with three ways of fusing S1 and S2."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


def conv_block(c_in, c_out):
    """Two 3 x 3 convolutions, each followed by batch normalisation and ReLU."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class Encoder(nn.Module):
    """Convolution blocks separated by 2 x 2 max pooling; returns the features of every level."""

    def __init__(self, c_in, widths):
        super().__init__()
        self.blocks = nn.ModuleList([conv_block(c_in, widths[0])] +
                                    [conv_block(a, b) for a, b in zip(widths[:-1], widths[1:])])

    def forward(self, x):
        features = []
        for k, block in enumerate(self.blocks):
            x = block(x if k == 0 else F.max_pool2d(x, 2))
            features.append(x)
        return features


class Decoder(nn.Module):
    """Transposed convolutions back to full resolution, stacking the encoder features (skip connections)."""

    def __init__(self, skip_widths, widths):
        super().__init__()
        self.ups, self.blocks = nn.ModuleList(), nn.ModuleList()
        c = skip_widths[-1]
        for k in reversed(range(len(widths) - 1)):
            self.ups.append(nn.ConvTranspose2d(c, widths[k], 2, stride=2))
            self.blocks.append(conv_block(widths[k] + skip_widths[k], widths[k]))
            c = widths[k]

    def forward(self, features):
        x = features[-1]
        for up, block, skip in zip(self.ups, self.blocks, reversed(features[:-1])):
            x = block(torch.cat([up(x), skip], 1))
        return x


class Head(nn.Conv2d):
    """1 x 1 convolution to one value per pixel, starting from the mean training biomass."""

    def __init__(self, c_in, bias=0.63):
        super().__init__(c_in, 1, 1)
        nn.init.constant_(self.bias, bias)


def widths_of(base, depth):
    return [base * 2 ** k for k in range(depth + 1)]


class UNet(nn.Module):
    """U-Net. With S1 and S2 stacked as input channels this is early (input-level) fusion."""

    def __init__(self, c_in, base=32, depth=4, n_s1=None):
        super().__init__()
        w = widths_of(base, depth)
        self.encoder, self.decoder, self.head = Encoder(c_in, w), Decoder(w, w), Head(w[0])

    def forward(self, x):
        return self.head(self.decoder(self.encoder(x))).squeeze(1)


class MidFusionUNet(nn.Module):
    """One encoder per sensor; their features are stacked at every level and decoded together."""

    def __init__(self, c_in, base=32, depth=4, n_s1=5):
        super().__init__()
        w = widths_of(base, depth)
        self.n_s1 = n_s1
        self.enc1, self.enc2 = Encoder(n_s1, w), Encoder(c_in - n_s1, w)
        self.decoder, self.head = Decoder([2 * c for c in w], w), Head(w[0])

    def forward(self, x):
        f1, f2 = self.enc1(x[:, :self.n_s1]), self.enc2(x[:, self.n_s1:])
        return self.head(self.decoder([torch.cat(pair, 1) for pair in zip(f1, f2)])).squeeze(1)


class LateFusionUNet(nn.Module):
    """One full U-Net per sensor; their last feature maps are stacked and combined per pixel."""

    def __init__(self, c_in, base=32, depth=4, n_s1=5):
        super().__init__()
        w = widths_of(base, depth)
        self.n_s1 = n_s1
        self.enc1, self.dec1 = Encoder(n_s1, w), Decoder(w, w)
        self.enc2, self.dec2 = Encoder(c_in - n_s1, w), Decoder(w, w)
        self.head = Head(2 * w[0])

    def forward(self, x):
        a = self.dec1(self.enc1(x[:, :self.n_s1]))
        b = self.dec2(self.enc2(x[:, self.n_s1:]))
        return self.head(torch.cat([a, b], 1)).squeeze(1)


class ResNetUNet(nn.Module):
    """U-Net decoder on a ResNet-18 encoder, optionally pretrained on ImageNet.

    The pretrained first convolution expects 3 RGB channels. For c_in channels its filters are averaged
    over RGB and repeated for every input channel, scaled by 3 / c_in, so the first layer's response to
    standardised inputs keeps the same magnitude.
    """

    def __init__(self, c_in, pretrained=True, n_s1=None):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet18(weights=weights)
        conv = nn.Conv2d(c_in, 64, 7, stride=2, padding=3, bias=False)
        if pretrained:
            with torch.no_grad():
                conv.weight.copy_(r.conv1.weight.mean(1, keepdim=True).repeat(1, c_in, 1, 1) * 3 / c_in)
        self.stem = nn.Sequential(conv, r.bn1, r.relu)                       # 1/2 resolution, 64 channels
        self.layers = nn.ModuleList([nn.Sequential(r.maxpool, r.layer1), r.layer2, r.layer3, r.layer4])
        skips, widths = [64, 64, 128, 256], [256, 128, 64, 32]
        self.blocks = nn.ModuleList()
        c = 512
        for skip, width in zip(reversed(skips), widths):
            self.blocks.append(conv_block(c + skip, width))
            c = width
        self.final = conv_block(c, 16)                                         # back to full resolution
        self.head = Head(16)

    def forward(self, x):
        features = [self.stem(x)]
        for layer in self.layers:
            features.append(layer(features[-1]))
        y = features[-1]
        for block, skip in zip(self.blocks, reversed(features[:-1])):
            y = block(torch.cat([F.interpolate(y, scale_factor=2, mode="nearest"), skip], 1))
        y = self.final(F.interpolate(y, scale_factor=2, mode="nearest"))
        return self.head(y).squeeze(1)


def build(name, c_in, n_s1, base=32, depth=4):
    if name == "unet":
        return UNet(c_in, base, depth)
    if name == "mid":
        return MidFusionUNet(c_in, base, depth, n_s1)
    if name == "late":
        return LateFusionUNet(c_in, base, depth, n_s1)
    if name in ("resnet18", "resnet18-imagenet"):
        return ResNetUNet(c_in, pretrained=name.endswith("imagenet"))
    raise ValueError(name)
