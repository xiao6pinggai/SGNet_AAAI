import numpy as np
import torch
from torch import nn

from lib.models.acs import AdaptiveCoordinateSelection
from lib.models.gcc import GazingConeCell
from lib.models.spconv_utils import replace_feature, spconv
from lib.models.src import ScanningRodCell


class SGNet(nn.Module):
    """Scan-then-Gaze network for moving object detection in video clips."""

    def __init__(self, heads, image_size, opt):
        super().__init__()
        img_num = opt.seqLen
        self.src = ScanningRodCell(
            opt.feat_channels, T_pooling=opt.T_pooling, downsample_mode=opt.downsample_mode,
        )
        self.acs = AdaptiveCoordinateSelection(opt.acs_threshold)
        grid_size = np.array([image_size[1], image_size[0], img_num - 1])
        self.gcc = GazingConeCell(opt.feat_channels[0], grid_size, opt=opt)
        self.heads = heads

        for head, channels in heads.items():
            is_heatmap = head == 'hm'
            prediction = spconv.SparseSequential(
                spconv.SubMConv3d(
                    self.gcc.num_point_features, 128, 3, padding=1,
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

    def forward(self, batch):
        images = batch['input']
        batch_size, _, frames, height, width = images.shape
        src_features = self.src(images)
        scores = src_features.mean(dim=1, keepdim=True).sigmoid()
        coords = self.acs(scores)
        batch_idx, frame_idx, y_idx, x_idx = coords.unbind(dim=1)
        flat_indices = (
            batch_idx * frames * height * width
            + frame_idx * height * width + y_idx * width + x_idx
        )
        dense_features = src_features.permute(0, 2, 3, 4, 1).reshape(-1, src_features.shape[1])
        sparse_features = self.gcc(dense_features[flat_indices], coords, batch_size)

        result = {'src_features': src_features}
        for head in self.heads:
            prediction = getattr(self, head)(sparse_features)
            if head == 'hm':
                prediction = replace_feature(prediction, prediction.features.sigmoid())
                result[head] = prediction.dense().clamp(min=1e-4, max=1 - 1e-4)
            else:
                result[head] = prediction.dense()
        return [result]
