import math

import torch
from torch import nn


class Normal_Conv3D_Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels, eps=0.001, momentum=0.1),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels, eps=0.001, momentum=0.1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv2(self.conv1(x))


class Upsample3D_Block(nn.Module):
    def __init__(self, in_channels, out_channels, T_upsample):
        super().__init__()
        scale = (2, 2, 2) if T_upsample else (1, 2, 2)
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=scale, mode='trilinear', align_corners=True),
            nn.Conv3d(in_channels, out_channels, 1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.upsample(x)


class UNet3DWithNormalConv3D(nn.Module):
    """Dense scanning U-Net used by SGNet."""

    def __init__(self, feat_channels, T_pooling=False, downsample_mode='maxpool'):
        super().__init__()
        c1, c2, c3, c4 = feat_channels
        stride = (2, 2, 2) if T_pooling else (1, 2, 2)

        def downsample(channels):
            if downsample_mode == 'maxpool':
                return nn.MaxPool3d(stride, stride)
            if downsample_mode == 'stride':
                kernel = (3, 3, 3) if T_pooling else (1, 3, 3)
                padding = (1, 1, 1) if T_pooling else (0, 1, 1)
                return nn.Conv3d(channels, channels, kernel, stride=stride, padding=padding)
            raise ValueError(f'Unknown downsample_mode: {downsample_mode}')

        self.down1 = downsample(c1)
        self.down2 = downsample(c2)
        self.down3 = downsample(c3)
        self.enc_conv1 = Normal_Conv3D_Block(3, c1)
        self.enc_conv2 = Normal_Conv3D_Block(c1, c2)
        self.enc_conv3 = Normal_Conv3D_Block(c2, c3)
        self.enc_conv4 = Normal_Conv3D_Block(c3, c4)

        # This block is registered for the released checkpoint and optimizer layout.
        self.dec_conv4 = Normal_Conv3D_Block(2 * c4, c4)
        self.dec_conv3 = Normal_Conv3D_Block(2 * c3, c3)
        self.dec_conv2 = Normal_Conv3D_Block(2 * c2, c2)
        self.dec_conv1 = Normal_Conv3D_Block(2 * c1, c1)
        self.upsample3 = Upsample3D_Block(c4, c3, T_pooling)
        self.upsample2 = Upsample3D_Block(c3, c2, T_pooling)
        self.upsample1 = Upsample3D_Block(c2, c1, T_pooling)

        self.final_conv = nn.Conv3d(c1, c1, 1)
        nn.init.normal_(self.final_conv.weight, mean=0, std=0.01)
        nn.init.constant_(self.final_conv.bias, -math.log(0.99 / 0.01))

    def forward(self, x):
        enc1 = self.enc_conv1(x)
        enc2 = self.enc_conv2(self.down1(enc1))
        enc3 = self.enc_conv3(self.down2(enc2))
        bottleneck = self.enc_conv4(self.down3(enc3))
        dec3 = self.dec_conv3(torch.cat([self.upsample3(bottleneck), enc3], dim=1))
        dec2 = self.dec_conv2(torch.cat([self.upsample2(dec3), enc2], dim=1))
        dec1 = self.dec_conv1(torch.cat([self.upsample1(dec2), enc1], dim=1))
        return self.final_conv(dec1)
