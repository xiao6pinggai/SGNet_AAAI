import numpy as np
import torch
from torch import nn

from lib.models.noramlconv_unet3d2_1 import UNet3DWithNormalConv3D
from lib.models.spconv_unet import UNetV2_3_T_nodown_v2
from lib.models.spconv_utils import replace_feature, spconv


class Img2PointsSmallObjectDetection(nn.Module):
    """Scan dense clips and detect on the selected sparse coordinates."""

    def __init__(
        self, heads, image_size, img_num, layers, thresh, feat_channels,
        T_pooling, downsample_mode, net1name, opt,
    ):
        super().__init__()
        if net1name != 'Unet3' or layers != 3.61:
            raise ValueError('SGNet uses Unet3 with sparse backbone layers=3.61.')
        self.I2PNet = UNet3DWithNormalConv3D(
            feat_channels, T_pooling=T_pooling, downsample_mode=downsample_mode,
        )
        self.thresh = thresh
        grid_size = np.array([image_size[1], image_size[0], img_num - 1])
        self.sp_backbone = UNetV2_3_T_nodown_v2(feat_channels[0], grid_size, opt=opt)
        self.heads = heads

        for head, channels in heads.items():
            is_heatmap = head == 'hm'
            prediction = spconv.SparseSequential(
                spconv.SubMConv3d(
                    self.sp_backbone.num_point_features, 128, 3, padding=1,
                    bias=False, indice_key=f'subm1{head}',
                ),
                nn.ReLU(),
                spconv.SubMConv3d(
                    128, channels, 3, padding=1, bias=is_heatmap, indice_key=f'subm2{head}',
                ),
            )
            if is_heatmap:
                nn.init.constant_(prediction[-1].bias, -2.19)
            setattr(self, head, prediction)

            # These legacy tensors retain checkpoint keys and seeded initialization order.
            self.tau = nn.Parameter(torch.ones(1))
            self.conv_std = nn.Sequential(
                nn.AdaptiveAvgPool2d(1), nn.Conv2d(img_num, img_num, 1), nn.ReLU(inplace=True),
            )

    def get_mask_by_mean_std(self, soft_mask):
        mean = soft_mask.mean(dim=(-2, -1), keepdim=True)
        std = soft_mask.std(dim=(-2, -1), keepdim=True)
        mask = (soft_mask > mean + self.thresh * std).float()

        # Retain at least 50 points per clip for the sparse backbone.
        mask_flat = mask.flatten(1)
        scores_flat = soft_mask.flatten(1)
        min_points = min(50, scores_flat.shape[1])
        valid_counts = mask_flat.sum(dim=1)
        for index in range(mask.shape[0]):
            if valid_counts[index] < min_points:
                top_indices = scores_flat[index].topk(min_points).indices
                mask_flat[index].zero_()
                mask_flat[index, top_indices] = 1.0
        return mask

    def forward(self, batch):
        images = batch['input']
        batch_size, _, frames, height, width = images.shape
        scan_features = self.I2PNet(images)
        scores = scan_features.mean(dim=1, keepdim=True).sigmoid()
        coords = torch.nonzero(self.get_mask_by_mean_std(scores).squeeze(1)).contiguous()
        batch_idx, frame_idx, y_idx, x_idx = coords.unbind(dim=1)
        flat_indices = (
            batch_idx * frames * height * width
            + frame_idx * height * width + y_idx * width + x_idx
        )
        dense_features = scan_features.permute(0, 2, 3, 4, 1).reshape(-1, scan_features.shape[1])
        sparse_features = self.sp_backbone(dense_features[flat_indices], coords, batch_size)

        result = {'hm_large_heatmap': scan_features}
        for head in self.heads:
            prediction = getattr(self, head)(sparse_features)
            if head == 'hm':
                prediction = replace_feature(prediction, prediction.features.sigmoid())
                result[head] = prediction.dense().clamp(min=1e-4, max=1 - 1e-4)
            else:
                result[head] = prediction.dense()
        return [result]


def I2PSOD(
    heads, image_size=(1024, 1024), img_num=10, layers=3.61, thresh=3,
    feat_channels=(8, 8, 8, 8), T_pooling=False, downsample_mode='maxpool',
    net1name='Unet3', *, opt,
):
    return Img2PointsSmallObjectDetection(
        heads, image_size, img_num, layers, thresh, feat_channels,
        T_pooling, downsample_mode, net1name, opt,
    )
