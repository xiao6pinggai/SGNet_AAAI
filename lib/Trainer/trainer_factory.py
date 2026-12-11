from lib.Trainer.ctdet_points import CtdetTrainer_points


trainer_factory = {
    'ctdet_points': CtdetTrainer_points,
}


def get_trainer(opt, model, optimizer):
    return trainer_factory[opt.task](opt, model, optimizer)
