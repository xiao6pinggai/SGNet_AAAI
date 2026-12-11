import torch

from lib.models.I2PSOD import I2PSOD


def model_lib(model_chose):
    return {'I2PSOD': I2PSOD}[model_chose]


def get_det_net(heads, model_name, img_size, img_num, opt, thresh=None):
    model_func = model_lib(model_name)
    return model_func(
        heads, image_size=img_size, img_num=img_num, layers=opt.layers,
        thresh=opt.thresh if thresh is None else thresh, feat_channels=opt.feat_channels,
        T_pooling=opt.T_pooling, downsample_mode=opt.downsample_mode,
        net1name=opt.net1name, opt=opt,
    )


def load_model(model, model_path, optimizer=None, resume=False, lr=None, lr_step=None):
    start_epoch = 0
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
    state_dict = {
        key[len('module.'):] if key.startswith('module.') else key: tensor
        for key, tensor in checkpoint['state_dict'].items()
    }
    model.load_state_dict(state_dict, strict=True)
    print(f"Strictly loaded {model_path} (epoch {checkpoint['epoch']}, {len(state_dict)} tensors).")

    # resume optimizer parameters
    if optimizer is not None and resume:
        if 'optimizer' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
            start_epoch = checkpoint['epoch']
            start_lr = lr
            for step in lr_step:
                if start_epoch >= step:
                    start_lr *= 0.1
            for param_group in optimizer.param_groups:
                param_group['lr'] = start_lr
            print('Resumed optimizer with start lr', start_lr)
        else:
            print('No optimizer parameters in checkpoint.')
    if optimizer is not None:
        return model, optimizer, start_epoch
    else:
        return model


def save_model(path, epoch, model, optimizer=None):
    if isinstance(model, torch.nn.DataParallel):
        state_dict = model.module.state_dict()
    else:
        state_dict = model.state_dict()
    data = {'epoch': epoch,
            'state_dict': state_dict}
    if not (optimizer is None):
        data['optimizer'] = optimizer.state_dict()
    torch.save(data, path)
