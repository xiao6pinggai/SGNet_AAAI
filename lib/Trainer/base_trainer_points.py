import os
from itertools import islice
from time import perf_counter

import torch

from lib.test_utils.test import test
from lib.utils1.utils import AverageMeter


class ModelWithLoss(torch.nn.Module):
    def __init__(self, model, loss):
        super().__init__()
        self.model = model
        self.loss = loss

    def forward(self, batch):
        return self.loss(self.model(batch), batch)


class BaseTrainer:
    def __init__(self, opt, model, optimizer=None):
        self.opt = opt
        self.optimizer = optimizer
        self.loss_stats, loss = self._get_losses(opt)
        self.model_with_loss = ModelWithLoss(model, loss)

    def set_device(self, gpus, device):
        if len(gpus) > 1:
            self.model_with_loss = torch.nn.DataParallel(self.model_with_loss, device_ids=gpus)
        self.model_with_loss.to(device)
        for state in self.optimizer.state.values():
            for name, tensor in state.items():
                if isinstance(tensor, torch.Tensor):
                    state[name] = tensor.to(device=device, non_blocking=True)

    def _get_losses(self, opt):
        raise NotImplementedError

    def train(self, epoch, data_loader):
        self.model_with_loss.train()
        meters = {name: AverageMeter() for name in self.loss_stats}
        num_iters = len(data_loader) // self.opt.data_sampling
        epoch_start = start = perf_counter()
        for step, (_, batch) in enumerate(islice(data_loader, num_iters)):
            batch = {name: tensor.to(self.opt.device, non_blocking=True) for name, tensor in batch.items()}
            loss, stats = self.model_with_loss(batch)
            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()

            values = {name: stats[name].detach().mean().item() for name in meters}
            for name, value in values.items():
                meters[name].update(value, batch['input'].shape[0])
            if step % 150 == 0:
                metrics = ', '.join(f'{name}={value:.4f}' for name, value in values.items())
                print(f'epoch={epoch}, iters={step + 1}/{num_iters}, time={perf_counter() - start:.4f}, {metrics}')
            start = perf_counter()

        stats = {name: meter.avg for name, meter in meters.items()}
        stats['time'] = (perf_counter() - epoch_start) / 60.0
        return stats, {}

    def val(self, epoch, data_loader, base_s, dataset, modelPath, model_path_name):
        torch.cuda.empty_cache()
        results = test(
            self.opt, 'test', modelPath, show_flag=False,
            results_name=os.path.join(model_path_name, 'results_latest'), save_mat=True, DataVal=dataset,
        )
        return results, [], []
