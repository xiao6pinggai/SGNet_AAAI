from functools import partial

import torch
from torch import nn

from lib.models.cos_update_v23 import TripletMotionConsistencyMotionPairSparseConv
from lib.models.spconv_backbone import post_act_block
from lib.models.spconv_utils import replace_feature, spconv


def parse_triplet_values(value, name):
    values = value.strip().strip('[]()').replace(',', ' ').split()
    if len(values) == 1:
        values *= 3
    if len(values) != 3:
        raise ValueError(f'{name} requires one value or three skip-level values.')
    return tuple(int(item) for item in values)


def parse_mfe_skip(value):
    values = value.strip().strip('[]()').replace(',', ' ').split()
    if len(values) == 1 and len(values[0]) == 3:
        values = list(values[0])
    true = {'1', 'true', 't', 'yes', 'y'}
    false = {'0', 'false', 'f', 'no', 'n'}
    if len(values) != 3 or any(item.lower() not in true | false for item in values):
        raise ValueError('MFE_skip requires three boolean switches.')
    return tuple(item.lower() in true for item in values)


class UNetV2_3_T_nodown_v2(nn.Module):
    """Sparse gazing U-Net with trajectory attention on its three skip levels."""

    def __init__(self, input_channels, grid_size, *, opt):
        super().__init__()
        self.sparse_shape = grid_size[::-1] + [1, 0, 0]
        self.mfe_skip = parse_mfe_skip(opt.MFE_skip)
        self.num_point_features = 16

        norm_fn = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)
        block = partial(post_act_block, norm_fn=norm_fn)
        stride = (1, 2, 2)
        self.conv_input = spconv.SparseSequential(
            spconv.SubMConv3d(input_channels, 16, 3, padding=1, bias=False, indice_key='subm1'),
            norm_fn(16),
            nn.ReLU(),
        )
        self.conv1 = spconv.SparseSequential(
            block(16, 16, 3, padding=1, indice_key='subm1'),
            block(16, 16, 3, padding=1, indice_key='subm1'),
        )
        self.conv2 = spconv.SparseSequential(
            block(16, 32, 3, stride=stride, padding=1, indice_key='spconv2', conv_type='spconv'),
            block(32, 32, 3, padding=1, indice_key='subm2'),
        )
        self.conv3 = spconv.SparseSequential(
            block(32, 64, 3, stride=stride, padding=1, indice_key='spconv3', conv_type='spconv'),
            block(64, 64, 3, padding=1, indice_key='subm3'),
        )

        self.x_bottle_down = spconv.SparseSequential(
            block(64, 128, 3, stride=stride, padding=1, indice_key='spconv_b', conv_type='spconv'),
        )
        self.x_bottle_enhancement = block(128, 128, 3, padding=1, indice_key='bottle_3')
        self.x_bottle_up = spconv.SparseSequential(
            block(128, 64, 3, stride=stride, padding=1, indice_key='spconv_b', conv_type='inverseconv'),
        )
        topks = parse_triplet_values(opt.tmc_topk, 'tmc_topk')
        windows = parse_triplet_values(opt.tmc_window_size, 'tmc_window_size')
        taa = partial(
            TripletMotionConsistencyMotionPairSparseConv,
            hidden_ratio=opt.tmc_hidden_ratio, pos_hidden=opt.tmc_pos_hidden,
            chunk_size=opt.tmc_chunk_size,
        )
        self.shortcut1 = taa(16, topk=topks[0], window_size=windows[0])
        self.shortcut2 = taa(32, topk=topks[1], window_size=windows[1])
        self.shortcut3 = taa(64, topk=topks[2], window_size=windows[2])

        self.conv_up_m3 = block(128, 64, 3, padding=1, indice_key='subm3')
        self.inv_conv3 = block(64, 32, 3, stride=stride, padding=1, indice_key='spconv3', conv_type='inverseconv')
        self.conv_up_m2 = block(64, 32, 3, padding=1, indice_key='subm2')
        self.inv_conv2 = block(32, 16, 3, stride=stride, padding=1, indice_key='spconv2', conv_type='inverseconv')
        self.conv_up_m1 = block(32, 16, 3, padding=1, indice_key='subm1')
        self.conv5 = spconv.SparseSequential(block(16, 16, 3, padding=1, indice_key='subm1'))

    @staticmethod
    def UR_block_forward(lateral, bottom, merge, upsample):
        features = torch.cat((bottom.features, lateral.features), dim=1)
        sparse = replace_feature(lateral, features)
        merged = merge(sparse).features
        residual = features.reshape(features.shape[0], merged.shape[1], 2).sum(dim=2)
        return upsample(replace_feature(sparse, merged + residual))

    def forward(self, features, coords, batch_size):
        sparse = spconv.SparseConvTensor(
            features=features, indices=coords.int(), spatial_shape=self.sparse_shape,
            batch_size=batch_size,
        )
        x1 = self.conv1(self.conv_input(sparse))
        x2 = self.conv2(x1)
        x3 = self.conv3(x2)
        bottle = self.x_bottle_up(self.x_bottle_enhancement(self.x_bottle_down(x3)))

        if self.mfe_skip[2]:
            x3 = replace_feature(x3, self.shortcut3(x3))
        up3 = self.UR_block_forward(x3, bottle, self.conv_up_m3, self.inv_conv3)

        if self.mfe_skip[1]:
            x2 = replace_feature(x2, self.shortcut2(x2))
        up2 = self.UR_block_forward(x2, up3, self.conv_up_m2, self.inv_conv2)

        if self.mfe_skip[0]:
            x1 = replace_feature(x1, self.shortcut1(x1))
        return self.UR_block_forward(x1, up2, self.conv_up_m1, self.conv5)
