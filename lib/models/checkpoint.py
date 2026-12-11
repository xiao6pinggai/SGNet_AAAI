import torch


# Prefixes from the originally released checkpoints.
_LEGACY_MODULE_NAMES = {
    'I2PNet': 'src',
    'sp_backbone': 'gcc',
}
_LEGACY_GCC_NAMES = {
    'conv_input': 'stem',
    'conv1': 'encoder1',
    'conv2': 'encoder2',
    'conv3': 'encoder3',
    'x_bottle_down': 'bottleneck_down',
    'x_bottle_enhancement': 'bottleneck_conv',
    'x_bottle_up': 'bottleneck_up',
    'shortcut1': 'taa1',
    'shortcut2': 'taa2',
    'shortcut3': 'taa3',
    'conv_up_m3': 'merge3',
    'conv_up_m2': 'merge2',
    'conv_up_m1': 'merge1',
    'inv_conv3': 'upsample3',
    'inv_conv2': 'upsample2',
    'conv5': 'output_conv',
}


def _sgnet_parameter_name(key):
    if key.startswith('module.'):
        key = key[len('module.'):]
    parts = key.split('.')
    parts[0] = _LEGACY_MODULE_NAMES.get(parts[0], parts[0])
    if parts[0] == 'gcc' and len(parts) > 1:
        parts[1] = _LEGACY_GCC_NAMES.get(parts[1], parts[1])
    return '.'.join(parts)


def load_model(model, model_path, optimizer=None, resume=False, lr=None, lr_step=None):
    start_epoch = 0
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
    state_dict = {}
    for key, tensor in checkpoint['state_dict'].items():
        key = _sgnet_parameter_name(key)
        if key in state_dict:
            raise ValueError(f'Duplicate checkpoint parameter after SGNet key conversion: {key}')
        state_dict[key] = tensor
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
