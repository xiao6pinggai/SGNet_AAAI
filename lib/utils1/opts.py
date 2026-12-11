import argparse
import json
import os

from path_setup import ROOT_DIR


def _parse_bool(value):
    value = value.lower()
    if value in ('true', '1', 'yes', 'on'):
        return True
    if value in ('false', '0', 'no', 'off'):
        return False
    raise argparse.ArgumentTypeError('expected true or false')


def _parse_int_list(value):
    try:
        return [int(item) for item in value.strip('[]()').split(',')]
    except ValueError as exc:
        raise argparse.ArgumentTypeError('expected comma-separated integers') from exc


class opts:
    def __init__(self):
        self.parser = argparse.ArgumentParser(description='SGNet for VISO and SDM-Car')
        p = self.parser

        p.add_argument('--datasetname', choices=['rs_car_new', 'sdm_car'], default='rs_car_new')  # SDM-Car: sdm_car
        p.add_argument('--data_dir', help='dataset root (default: depends on --datasetname)')
        p.add_argument('--K', type=int, help='detections per frame (VISO: 128, SDM-Car: 360)')
        # Pass --load_model "" for training from scratch.
        p.add_argument('--load_model', default=None, help='default: weights/<datasetname>/model_best_dis_f1_best.pth')
        p.add_argument('--save_dir', default=str(ROOT_DIR / 'outputs'))
        p.add_argument('--resume', type=_parse_bool, default=True)
        p.add_argument('--exp_name', default='SGNet')
        p.add_argument('--discribe', default='SGNet')
        p.add_argument('--gpus', default='0')
        p.add_argument('--num_workers', type=int, default=12)

        # Both datasets use the same model and training settings.
        p.add_argument('--task', choices=['ctdet_points'], default='ctdet_points')
        p.add_argument('--model_name', choices=['I2PSOD'], default='I2PSOD')
        p.add_argument('--net1name', choices=['Unet3'], default='Unet3')
        p.add_argument('--layers', type=float, default=3.61)
        p.add_argument('--feat_channels', type=_parse_int_list, default=[8, 8, 8, 8])
        p.add_argument('--T_pooling', type=_parse_bool, default=False)
        p.add_argument('--downsample_mode', default='maxpool')
        p.add_argument('--down_ratio', type=int, default=1)
        p.add_argument('--seqLen', type=int, default=10)
        p.add_argument('--thresh', type=float, default=3, help='ACS standard-deviation multiplier')
        p.add_argument('--MFE_skip', default='[1,1,1]')
        p.add_argument('--tmc_topk', default='[3,2,1]')
        p.add_argument('--tmc_window_size', default='[15,11,7]')
        p.add_argument('--tmc_hidden_ratio', type=float, default=0.5)
        p.add_argument('--tmc_pos_hidden', type=int, default=16)
        p.add_argument('--tmc_chunk_size', type=int, default=999999999)

        p.add_argument('--data_mode', choices=['multi'], default='multi')
        p.add_argument('--multi2multi', type=_parse_bool, default=True)
        p.add_argument('--num_epochs', type=int, default=45)
        p.add_argument('--batch_size', type=int, default=8)
        p.add_argument('--lr', type=float, default=0.001, help='learning rate for a batch of 4')
        p.add_argument('--lr_step', type=_parse_int_list, default=[10, 25, 35])
        p.add_argument('--seed', type=int, default=317)
        p.add_argument('--val_intervals', type=int, default=5)
        p.add_argument('--hm_flag', type=_parse_bool, default=True)
        p.add_argument('--hm_weight', type=float, default=1.0)
        p.add_argument('--wh_flag', type=_parse_bool, default=True)
        p.add_argument('--wh_weight', type=float, default=0.1)
        p.add_argument('--off_flag', type=_parse_bool, default=True)
        p.add_argument('--off_weight', type=float, default=1.0)
        p.add_argument('--hm_large_heatmap_flag', type=_parse_bool, default=True)
        p.add_argument('--hm_large_heatmap_weight', type=float, default=1.0)
        p.add_argument('--show_results', type=_parse_bool, default=False)
        p.add_argument('--run_test_after_train', action='store_true')
        p.add_argument('--metric', type=json.loads, default={}, help='override inference and distance F1 options')

    def parse(self, args=None):
        opt = self.parser.parse_args(args)
        if opt.datasetname == 'rs_car_new':
            opt.data_dir = opt.data_dir or '/root/autodl-tmp/RsCarData_New_Part'  # SDM-Car: /root/autodl-tmp/SDM-Car-New
            opt.xmlname = 'xml1new'  # SDM-Car: xml1
            opt.K = 128 if opt.K is None else opt.K  # SDM-Car: 360
            opt.eval_conf_thresholds = (0.20, 0.25, 0.30)  # SDM-Car: (0.15, 0.20, 0.25, 0.30, 0.35)
        elif opt.datasetname == 'sdm_car':
            opt.data_dir = opt.data_dir or '/root/autodl-tmp/SDM-Car-New'
            opt.xmlname = 'xml1'
            opt.K = 360 if opt.K is None else opt.K
            opt.eval_conf_thresholds = (0.15, 0.20, 0.25, 0.30, 0.35)

        opt.data_dir = os.path.join(os.path.abspath(os.path.expanduser(opt.data_dir)), '')
        opt.dataName = os.path.basename(os.path.normpath(opt.data_dir))
        if opt.load_model is None:
            # VISO: weights/rs_car_new/. SDM-Car: weights/sdm_car/.
            opt.load_model = str(ROOT_DIR / 'weights' / opt.datasetname / 'model_best_dis_f1_best.pth')

        opt.metric = {
            'inference': True,
            'run_f1': True,
            'save_json': True,
            'save_mat': True,
            'f1_mode': ['dis'],
            'best_metric': 'dis_f1_best',
            **opt.metric,
        }
        opt.data_sampling = opt.seqLen
        opt.lr = opt.lr / 4 * opt.batch_size
        opt.gpus_str = opt.gpus
        opt.gpus = [int(gpu) for gpu in opt.gpus.split(',')]
        return opt
