import math
import os

import cv2
import numpy as np
from torch.utils.data import Dataset

from lib.dataset.data_aug.data_aug import RandomSampleCrop
from lib.utils1.augmentations import Augmentation_st
from lib.utils1.image import affine_transform, draw_umich_gaussian, gaussian_radius, get_affine_transform


class CTDetDataset(Dataset):
    def get_im_ids(self, img_id):
        info = self.coco.imgs[img_id]
        frames = self.video_to_images[info['video_id']]
        frame_number = info['video_frame_id']
        start = min(frame_number - 1, max(len(frames) - self.seqLen, 0))
        clip = frames[start:start + self.seqLen]
        return clip + [clip[-1]] * (self.seqLen - len(clip)), frame_number

    def get_heatmap_large_gaussian(self, output_h, output_w, transform, boxes, classes):
        heatmap = np.zeros((self.num_classes, output_h, output_w), dtype=np.float32)
        for box, cls_id in zip(boxes[:self.max_objs], classes):
            box = box.copy()
            box[:2] = affine_transform(box[:2], transform)
            box[2:4] = affine_transform(box[2:4], transform)
            w, h = box[2] - box[0], box[3] - box[1]
            sigma_x, sigma_y = w / 3.0, h / 3.0
            if sigma_x < 1e-2 or sigma_y < 1e-2:
                continue

            center = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2], dtype=np.float32)
            center_x, center_y = center.astype(np.int32)
            radius_x, radius_y = math.ceil(w), math.ceil(h)
            left, right = max(0, center_x - radius_x), min(output_w, center_x + radius_x + 1)
            top, bottom = max(0, center_y - radius_y), min(output_h, center_y + radius_y + 1)
            if left >= right or top >= bottom:
                continue
            xs = np.arange(left, right, dtype=np.float32) - center_x
            ys = np.arange(top, bottom, dtype=np.float32) - center_y
            xx, yy = np.meshgrid(xs, ys)
            gaussian = np.exp(-0.5 * ((xx ** 2) / (sigma_x ** 2) + (yy ** 2) / (sigma_y ** 2)))
            region = heatmap[int(cls_id), top:bottom, left:right]
            np.maximum(region, gaussian, out=region)
        return heatmap

    def get_heatmap(self, output_h, output_w, transform, boxes, classes):
        hm = np.zeros((self.num_classes, output_h, output_w), dtype=np.float32)
        wh = np.zeros((self.max_objs, 2), dtype=np.float32)
        reg = np.zeros_like(wh)
        ind = np.zeros(self.max_objs, dtype=np.int64)
        reg_mask = np.zeros(self.max_objs, dtype=np.uint8)

        for index, (box, cls_id) in enumerate(zip(boxes[:self.max_objs], classes)):
            box[:2] = affine_transform(box[:2], transform)
            box[2:4] = affine_transform(box[2:4], transform)
            w = np.clip(box[2] - box[0], 0, output_w - 1)
            h = np.clip(box[3] - box[1], 0, output_h - 1)
            if h <= 0 or w <= 0:
                continue

            radius = max(0, int(gaussian_radius((math.ceil(h), math.ceil(w)))))
            center = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2], dtype=np.float32)
            center[0] = np.clip(center[0], 0, output_w - 1)
            center[1] = np.clip(center[1], 0, output_h - 1)
            center_int = center.astype(np.int32)
            draw_umich_gaussian(hm[int(cls_id)], center_int, radius)
            wh[index] = w, h
            ind[index] = center_int[1] * output_w + center_int[0]
            reg[index] = center - center_int
            reg_mask[index] = 1
        return {'hm': hm, 'wh': wh, 'reg': reg, 'ind': ind, 'reg_mask': reg_mask}

    def _read_annotations(self, img_id):
        annotations = self.coco.imgToAnns[img_id]
        return [
            [x, y, x + w, y + h, self.cat_ids[ann['category_id']]]
            for ann in annotations
            for x, y, w, h in (ann['bbox'],)
        ]

    def get_single(self, img_id):
        filename = os.path.join(self.img_dir, self.coco.imgs[img_id]['file_name'])
        image = cv2.imread(filename)
        if image is None:
            raise ValueError(f'Cannot read training frame: {filename}')

        annotations = self._read_annotations(img_id)
        if self.split == 'train':
            height, width = image.shape[:2]
            target_h, target_w = self.resolution_ori
            if height != target_h or width != target_w:
                image = cv2.copyMakeBorder(
                    image, 0, target_h - height, 0, target_w - width, cv2.BORDER_CONSTANT,
                )
            image, annotations = self.apply_aug(image, annotations)
        else:
            image = image.astype(np.float32) / 255.0
            annotations = np.asarray(annotations).reshape(-1, 5)

        height, width = image.shape[:2]
        output_h, output_w = height // self.opt.down_ratio, width // self.opt.down_ratio
        center = np.array([width / 2.0, height / 2.0], dtype=np.float32)
        transform = get_affine_transform(center, max(height, width) * 1.0, 0, [output_w, output_h])
        boxes = annotations[:, :4].tolist()
        classes = annotations[:, 4].tolist()
        targets = self.get_heatmap(output_h, output_w, transform, boxes, classes)
        targets['hm_large_heatmap'] = self.get_heatmap_large_gaussian(output_h, output_w, transform, boxes, classes)
        targets['input'] = ((image - self.mean) / self.std).transpose(2, 0, 1)
        return targets

    def get_aug(self, annotations):
        scale = np.random.choice(np.arange(0.9, 1.2, 0.1))
        height, width = self.resolution_ori
        center = np.array([width / 2.0, height / 2.0], dtype=np.float32)
        self.trans_ori = get_affine_transform(center, max(height, width) * scale, 0, [width, height])
        crop_centers = []
        for annotation in annotations:
            point = affine_transform(annotation, self.trans_ori)
            if 0 < point[0] < height and 0 < point[1] < width:
                crop_centers.append(point)
        crop_center = None
        if crop_centers:
            crop_center = crop_centers[np.random.randint(len(crop_centers))][:2][::-1]
        self.crop = RandomSampleCrop(self.resolution_ori, self.resolution, anno_coord=crop_center)
        self.aug = Augmentation_st()

    def apply_aug(self, image, annotations):
        height, width = self.resolution_ori
        image = cv2.warpAffine(image, self.trans_ori, (width, height), flags=cv2.INTER_LINEAR)
        for box in annotations:
            box[:2] = affine_transform(box[:2], self.trans_ori)
            box[2:4] = affine_transform(box[2:4], self.trans_ori)
        image, annotations = self.crop(image, np.asarray(annotations).reshape(-1, 5))
        image, boxes = self.aug(image, annotations[:, :4])
        annotations[:, :4] = boxes
        return image / 255.0, annotations

    def __getitem__(self, index):
        image_id = self.images[index]
        clip, frame_number = self.get_im_ids(image_id)
        if self.split == 'train':
            self.get_aug(self._read_annotations(image_id))
        elif self.opt.multi2multi and (frame_number - 1) % self.seqLen and clip[0] == image_id:
            return image_id, {}

        frames = [self.get_single(img_id) for img_id in clip]
        targets = {
            key: np.stack(
                [frame[key] for frame in frames],
                axis=1 if key in ('input', 'hm', 'hm_large_heatmap') else 0,
            )
            for key in frames[0]
        }
        return clip[0], targets
