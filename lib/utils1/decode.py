import torch
import torch.nn.functional as F

from lib.utils1.utils import _gather_feat, _transpose_and_gather_feat


def _nms(heat):
    local_max = F.max_pool2d(heat, 3, stride=1, padding=1)
    return heat * (local_max == heat).float()


def _topk(scores, K):
    batch, classes, height, width = scores.shape
    class_scores, indices = torch.topk(scores.reshape(batch, classes, -1), K)
    indices = indices % (height * width)
    ys = (indices / width).int().float()
    xs = (indices % width).int().float()

    top_scores, top_indices = torch.topk(class_scores.reshape(batch, -1), K)
    labels = (top_indices / K).int()
    indices = _gather_feat(indices.reshape(batch, -1, 1), top_indices).reshape(batch, K)
    ys = _gather_feat(ys.reshape(batch, -1, 1), top_indices).reshape(batch, K)
    xs = _gather_feat(xs.reshape(batch, -1, 1), top_indices).reshape(batch, K)
    return top_scores, indices, labels, ys, xs


def ctdet_decode(heat, wh, reg=None, K=100):
    batch = heat.shape[0]
    scores, indices, labels, ys, xs = _topk(_nms(heat), K)
    xs = xs.reshape(batch, K, 1)
    ys = ys.reshape(batch, K, 1)
    if reg is not None:
        offsets = _transpose_and_gather_feat(reg, indices).reshape(batch, K, 2)
        xs = xs + offsets[..., :1]
        ys = ys + offsets[..., 1:]
    else:
        xs = xs + 0.5
        ys = ys + 0.5

    wh = _transpose_and_gather_feat(wh, indices).reshape(batch, K, 2)
    half_width = wh[..., :1] / 2
    half_height = wh[..., 1:] / 2
    return torch.cat(
        (xs - half_width, ys - half_height, xs + half_width, ys + half_height,
         scores.reshape(batch, K, 1), labels.reshape(batch, K, 1).float()),
        dim=2,
    )
