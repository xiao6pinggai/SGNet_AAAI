import json
import os
from collections import defaultdict

import numpy as np
from pycocotools.coco import COCO
from torch.utils.data import Dataset


class CocoVideoDataset(Dataset):
    num_classes = 1
    category_ids = (1, 2)
    cat_ids = {1: 0, 2: 1}

    def __init__(self, opt, split):
        super().__init__()
        self.opt = opt
        self.img_dir = opt.data_dir
        self.split = split
        self.max_objs = opt.K
        self.seqLen = opt.seqLen
        if split == 'train':
            self.resolution = self.train_resolution.copy()
            annotation = 'train_mot_new.json'
        else:
            self.resolution = self.test_resolution.copy()
            annotation = self.test_annotations

        self.coco = COCO(os.path.join(self.img_dir, 'annotations', annotation))
        self.images = self.coco.getImgIds()
        self.video_to_images = defaultdict(list)
        for image in self.coco.dataset['images']:
            self.video_to_images[image['video_id']].append(image['id'])
        print(f'Loaded {len(self.images)} {split} samples')

    def __len__(self):
        return len(self.images)

    def save_results(self, results, save_dir, time_str):
        detections = []
        for image_id, by_class in results.items():
            for class_id, boxes in by_class.items():
                for x1, y1, x2, y2, score in np.asarray(boxes, dtype=np.float32):
                    if score <= 0 or x2 <= x1 or y2 <= y1:
                        continue
                    detections.append({
                        'image_id': int(image_id),
                        'category_id': self.category_ids[class_id - 1],
                        'bbox': [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                        'score': float(score),
                    })
        path = os.path.join(save_dir, f'results_{time_str}.json')
        with open(path, 'w', encoding='utf-8') as file:
            json.dump(detections, file)
        print(path)
