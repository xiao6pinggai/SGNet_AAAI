import numpy as np

from lib.dataset.dataset.coco_video import CocoVideoDataset


class COCO_rs_car_new(CocoVideoDataset):
    train_resolution = [256, 256]  # SDM-Car: 320 × 320
    test_resolution = [1024, 1024]  # SDM-Car: 1080 × 1920
    resolution_ori = [512, 512]  # SDM-Car: 1088 × 1920, including training padding
    test_annotations = 'test1024_mot_new.json'  # SDM-Car: test_mot_new.json
    mean = np.full((1, 1, 3), 0.49965, dtype=np.float32)  # SDM-Car: 0.30695
    std = np.full((1, 1, 3), 0.08255, dtype=np.float32)  # SDM-Car: 0.21774
