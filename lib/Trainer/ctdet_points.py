import torch
import torch.nn.functional as F

from lib.Trainer.base_trainer_points import BaseTrainer
from lib.loss.losses import FocalLoss, RegL1Loss
from lib.utils1.utils import _sigmoid


class CtdetLoss(torch.nn.Module):
    def __init__(self, opt):
        super().__init__()
        self.crit = FocalLoss()
        self.crit_reg = RegL1Loss()
        self.opt = opt

    def forward(self, outputs, batch):
        opt = self.opt
        output = outputs[0]
        frames = output['hm'].shape[2]
        hm_loss = wh_loss = off_loss = hm_large_heatmap_loss = 0

        if opt.hm_large_heatmap_flag:
            scan = output['hm_large_heatmap']
            if scan.shape[1] > 1:
                scan = scan.mean(dim=1, keepdim=True)
            scan = _sigmoid(scan)
            scan_target = batch['hm_large_heatmap']
            if scan_target.shape[2:] != scan.shape[2:]:
                scan_target = F.interpolate(
                    scan_target, size=scan.shape[2:], mode='trilinear', align_corners=True,
                )

        for frame in range(frames):
            if opt.hm_flag:
                hm_loss += self.crit(output['hm'][:, :, frame].contiguous(), batch['hm'][:, :, frame])
            if opt.wh_flag:
                wh_loss += self.crit_reg(
                    output['wh'][:, :, frame].contiguous(), batch['reg_mask'][:, frame],
                    batch['ind'][:, frame], batch['wh'][:, frame],
                )
            if opt.off_flag:
                off_loss += self.crit_reg(
                    output['reg'][:, :, frame].contiguous(), batch['reg_mask'][:, frame],
                    batch['ind'][:, frame], batch['reg'][:, frame],
                )
            if opt.hm_large_heatmap_flag:
                hm_large_heatmap_loss += self.crit(scan[:, :, frame].contiguous(), scan_target[:, :, frame])

        hm_loss /= frames
        wh_loss /= frames
        off_loss /= frames
        hm_large_heatmap_loss /= frames
        loss = (
            opt.hm_weight * hm_loss + opt.wh_weight * wh_loss + opt.off_weight * off_loss
            + opt.hm_large_heatmap_weight * hm_large_heatmap_loss
        )
        return loss, {
            'loss': loss, 'hm_loss': hm_loss, 'wh_loss': wh_loss, 'off_loss': off_loss,
            'hm_large_heatmap_loss': hm_large_heatmap_loss,
        }


class CtdetTrainer_points(BaseTrainer):
    def _get_losses(self, opt):
        enabled_losses = (
            ('off_loss', opt.off_flag),
            ('hm_loss', opt.hm_flag),
            ('wh_loss', opt.wh_flag),
            ('hm_large_heatmap_loss', opt.hm_large_heatmap_flag),
        )
        return ['loss', *(name for name, enabled in enabled_losses if enabled)], CtdetLoss(opt)
