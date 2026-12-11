import torch
from torch import nn


class AdaptiveCoordinateSelection(nn.Module):
    """Adaptive Coordinate Selection (ACS) maps SRC scores to sparse coordinates."""

    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, scores):
        mean = scores.mean(dim=(-2, -1), keepdim=True)
        std = scores.std(dim=(-2, -1), keepdim=True)
        mask = (scores > mean + self.threshold * std).float()

        # Retain at least 50 points per clip for the sparse backbone.
        mask_flat = mask.flatten(1)
        scores_flat = scores.flatten(1)
        min_points = min(50, scores_flat.shape[1])
        valid_counts = mask_flat.sum(dim=1)
        for index in range(mask.shape[0]):
            if valid_counts[index] < min_points:
                top_indices = scores_flat[index].topk(min_points).indices
                mask_flat[index].zero_()
                mask_flat[index, top_indices] = 1.0
        return torch.nonzero(mask.squeeze(1)).contiguous()
