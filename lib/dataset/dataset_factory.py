from lib.dataset.dataset.coco_rs_car_new import COCO_rs_car_new
from lib.dataset.dataset.coco_sdm_car import COCO_sdm_car
from lib.dataset.sample.ctdet_sample import CTDetDataset


dataset_factory = {
    'rs_car_new': COCO_rs_car_new,
    'sdm_car': COCO_sdm_car,
}

_sample_factory = {
    'ctdet_points': CTDetDataset,
}


def get_dataset(opt):
    class Dataset(dataset_factory[opt.datasetname], _sample_factory[opt.task]):
        pass

    return Dataset
