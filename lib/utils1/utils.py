import torch


def _sigmoid(x):
    return torch.clamp(x.sigmoid_(), min=1e-4, max=1 - 1e-4)


def _gather_feat(features, indices):
    indices = indices.unsqueeze(2).expand(-1, -1, features.shape[2])
    return features.gather(1, indices)


def _transpose_and_gather_feat(features, indices):
    features = features.permute(0, 2, 3, 1).contiguous()
    features = features.view(features.shape[0], -1, features.shape[-1])
    return _gather_feat(features, indices)


class AverageMeter:
    def __init__(self):
        self.sum = 0
        self.count = 0
        self.avg = 0

    def update(self, value, count=1):
        self.sum += value * count
        self.count += count
        self.avg = self.sum / self.count
