import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import linear_sum_assignment

try:
    from lap import lapjv
except ImportError:
    lapjv = None


class DetectionMetric:
    """Accumulate per-video detection counts using one-to-one matching."""

    def __init__(self, mode, threshold):
        if mode not in ('dis', 'iou'):
            raise ValueError(f'Unsupported evaluation mode: {mode}')
        self.mode = mode
        self.threshold = threshold
        self.tp = self.fp = self.fn = 0

    @staticmethod
    def _match(cost):
        if lapjv is None:
            return linear_sum_assignment(cost)
        _, columns, rows = lapjv(cost, extend_cost=True)
        columns = columns[columns >= 0]
        return rows[columns], columns

    def update(self, gt, det):
        tp = 0
        if len(gt) and len(det):
            if self.mode == 'dis':
                gt_center = (gt[:, :2] + gt[:, 2:4]) / 2
                det_center = (det[:, :2] + det[:, 2:4]) / 2
                distance = np.sqrt(np.sum((gt_center[None] - det_center[:, None]) ** 2, axis=-1))
                distance[distance > self.threshold] = self.threshold + 10
                tp = np.count_nonzero(distance[self._match(distance)] < self.threshold)
            else:
                gt = gt[:, :4]
                det = det[:, :4]
                lo = np.maximum(det[:, None, :2], gt[None, :, :2])
                hi = np.minimum(det[:, None, 2:], gt[None, :, 2:])
                overlap = np.maximum(0, hi - lo)
                intersection = overlap[..., 0] * overlap[..., 1]
                det_area = (det[:, 2] - det[:, 0]) * (det[:, 3] - det[:, 1])
                gt_area = (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])
                iou = intersection / (det_area[:, None] + gt_area[None, :] - intersection + 1e-7)
                tp = np.count_nonzero(iou[self._match(-iou)] > self.threshold)
        self.tp += tp
        self.fn += len(gt) - tp
        self.fp += len(det) - tp

    def get_result(self, image_size, seq_len):
        precision = self.tp / (self.tp + self.fp + 1e-7)
        recall = self.tp / (self.tp + self.fn + 1e-7)
        f1 = 2 * recall * precision / (recall + precision + 1e-7)
        height, width = image_size
        return {
            'recall': recall * 100,
            'prec': precision * 100,
            'f1': f1 * 100,
            'pd': recall * 100,
            'fa_1': self.fp / (height * width * seq_len),
            'fa_2': self.fp / seq_len,
        }


def read_xml_boxes(path):
    root = ET.parse(path).getroot()
    return np.array([
        [int(box.findtext(coord)) for coord in ('xmin', 'ymin', 'xmax', 'ymax')]
        for box in root.findall('.//object/bndbox')
    ]).reshape(-1, 4)
