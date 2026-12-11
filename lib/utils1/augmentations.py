import numpy as np


class Augmentation_st:
    """Use one pair of flip decisions for every frame in a training clip."""

    def __init__(self):
        self.flip_horizontal = np.random.randint(2)
        self.flip_vertical = np.random.randint(2)

    def __call__(self, image, boxes):
        height, width = image.shape[:2]
        if self.flip_horizontal:
            image = image[:, ::-1]
            boxes = boxes.copy()
            boxes[:, 0:4:2] = width - boxes[:, 2::-2]
        if self.flip_vertical:
            image = image[::-1]
            boxes = boxes.copy()
            boxes[:, 1:4:2] = height - boxes[:, 3::-2]
        return image.astype(np.float32), boxes
