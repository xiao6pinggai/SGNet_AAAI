import os
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from lib.utils1.decode import ctdet_decode
from lib.utils1.post_process import ctdet_post_process


_IMAGE_IO_POOL = None
_IMAGE_IO_POOL_PID = None


def _get_image_io_pool():
    global _IMAGE_IO_POOL, _IMAGE_IO_POOL_PID
    pid = os.getpid()
    if _IMAGE_IO_POOL is None or _IMAGE_IO_POOL_PID != pid:
        _IMAGE_IO_POOL = ThreadPoolExecutor(max_workers=8)
        _IMAGE_IO_POOL_PID = pid
    return _IMAGE_IO_POOL


def _read_frame(path):
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Cannot read inference frame: {path}')
    return image


def preprocess(paths, dataset):
    frames = np.stack(list(_get_image_io_pool().map(_read_frame, paths)))
    height, width = frames.shape[1:3]
    image = (frames.astype(np.float32) / 255.0 - dataset.mean) / dataset.std
    meta = {
        'c': np.array([width / 2.0, height / 2.0], dtype=np.float32),
        's': float(max(height, width)),
        'out_height': height,
        'out_width': width,
    }
    return meta, frames, image.transpose(3, 0, 1, 2)[None]


@torch.no_grad()
def process(model, batch, K):
    output = model(batch)[-1]
    if batch['input'].is_cuda:
        torch.cuda.synchronize(batch['input'].device)
    forward_time = time.time()

    hm = output['hm'][0].transpose(0, 1)
    wh = output['wh'][0].transpose(0, 1)
    reg = output['reg'][0].transpose(0, 1) if 'reg' in output else None
    return output, ctdet_decode(hm, wh, reg=reg, K=K), forward_time


def post_process(detections, meta, num_classes):
    from lib.external1.nms import soft_nms

    detections = detections.unsqueeze(1).detach().cpu().numpy()
    processed = []
    raw = []
    for frame in detections:
        frame_boxes, = ctdet_post_process(
            frame.copy(), [meta['c']], [meta['s']], meta['out_height'], meta['out_width'], num_classes,
        )
        raw_boxes = {}
        nms_boxes = {}
        for class_id, boxes in frame_boxes.items():
            raw_boxes[class_id] = np.asarray(boxes, dtype=np.float32).reshape(-1, 5)
            nms_boxes[class_id] = raw_boxes[class_id].copy()
            soft_nms(nms_boxes[class_id], Nt=0.1, method=1)
        raw.append(raw_boxes)
        processed.append(nms_boxes)
    return processed, raw
