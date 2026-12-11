import numpy as np

from lib.dataset.dataset.coco_video import CocoVideoDataset


class COCO_sdm_car(CocoVideoDataset):
    train_resolution = [320, 320]
    test_resolution = [1080, 1920]
    resolution_ori = [1088, 1920]
    test_annotations = 'test_mot_new.json'
    mean = np.full((1, 1, 3), 0.30695, dtype=np.float32)
    std = np.full((1, 1, 3), 0.21774, dtype=np.float32)
