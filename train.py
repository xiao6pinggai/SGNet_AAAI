import os
from datetime import datetime

import torch
import torch.utils.data

from lib.Trainer.trainer_factory import get_trainer
from lib.dataset.dataset_factory import get_dataset
from lib.models.stNet import get_det_net, load_model, save_model
from lib.test_utils.test import test
from lib.utils1.logger import Logger
from lib.utils1.opts import opts


def run_test_after_training(opt, best_checkpoint_path):
    if not os.path.isfile(best_checkpoint_path):
        print("Best checkpoint not found; skip post-training test: {}".format(best_checkpoint_path))
        return

    opt.load_model = best_checkpoint_path
    opt.save_results_dir = opt.save_dir
    results_name = "results_{}".format(os.path.splitext(os.path.basename(best_checkpoint_path))[0])
    print("Running post-training test with {}".format(best_checkpoint_path))
    test(opt, "test", best_checkpoint_path, opt.show_results, results_name, True)


def main(opt):
    os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpus_str
    torch.manual_seed(opt.seed)
    opt.device = torch.device('cuda' if opt.gpus[0] >= 0 else 'cpu')

    now = datetime.now()
    time_str = now.strftime("%Y_%m_%d_%H_%M_%S")

    model_path_name = f'{opt.exp_name}_seglen{opt.seqLen}_{time_str}'
    opt.save_results_dir = os.path.join(opt.save_dir, f'{opt.datasetname}_{opt.data_mode}', opt.model_name)
    opt.save_dir = os.path.join(opt.save_results_dir, model_path_name)
    opt.save_log_dir = opt.save_dir
    os.makedirs(opt.save_dir, exist_ok=True)

    val_intervals = opt.val_intervals

    dataset = get_dataset(opt)


    DataVal = dataset(opt, 'test')
    val_loader = torch.utils.data.DataLoader(
        DataVal,
        batch_size=1,
        shuffle=False,
        num_workers=opt.num_workers,
        pin_memory=True,
    )

    DataTrain = dataset(opt, 'train')

    base_s = DataTrain.coco

    train_loader = torch.utils.data.DataLoader(
        DataTrain,
        batch_size=opt.batch_size,
        shuffle=True,
        num_workers=opt.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    print('Creating model...')
    if opt.off_flag:
        head = {'hm': DataTrain.num_classes, 'wh': 2, 'reg': 2}
    else:
        head = {'hm': DataTrain.num_classes, 'wh': 2}
    model = get_det_net(head, opt.model_name, DataTrain.resolution, opt.seqLen, opt)  # 建立模型 # DataTrain.resolution决定改模型的输入必须固定


    print(head)
    print(opt.model_name)

    optimizer = torch.optim.Adam(model.parameters(), opt.lr)  #设置优化器

    start_epoch = 0

    logger = Logger(opt) # 保存opt文件

    if opt.load_model != '':
        model, optimizer, start_epoch = load_model(
            model, opt.load_model, optimizer, opt.resume, opt.lr, opt.lr_step)  # 导入训练好的模型

    trainer = get_trainer(opt, model, optimizer)
    trainer.set_device(opt.gpus, opt.device)

    print('Starting training...')

    best = -1

    for epoch in range(start_epoch + 1, opt.num_epochs + 1):

        log_dict_train, _ = trainer.train(epoch, train_loader)

        logger.write('epoch: {} |'.format(epoch))


        model_save_path = os.path.join(opt.save_dir, 'model_last.pth')
        save_model(model_save_path, epoch, model, optimizer)

        for k, v in log_dict_train.items():
            logger.write('{} {:8f} | '.format(k, v))
        if val_intervals > 0 and epoch % val_intervals == 0 and epoch >= 10:

            save_model(os.path.join(opt.save_dir, 'model_{}.pth'.format(epoch)), epoch, model, optimizer)
            with torch.no_grad():
                log_dict_val, _, _ = trainer.val(epoch, val_loader, base_s, DataVal, model_save_path, model_path_name)
            logger.write('eval results: ')
            for k, v in log_dict_val.items():
                logger.write('{} {:8f} | '.format(k, v))
            eval_mode_metric = opt.metric.get('best_metric', 'dis_f1_best')
            if log_dict_val[eval_mode_metric] > best:
                best = log_dict_val[eval_mode_metric]
                save_model(os.path.join(opt.save_dir, f'model_best_{eval_mode_metric}.pth'),
                           epoch, model)
        logger.write('\n')

        if epoch in opt.lr_step:
            # save_model(os.path.join(opt.save_dir, 'model_{}.pth'.format(epoch)),
            #            epoch, model, optimizer)
            lr = opt.lr * (0.1 ** (opt.lr_step.index(epoch) + 1))
            print('Drop LR to', lr)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
    logger.close()

    if opt.run_test_after_train:
        best_metric = opt.metric.get("best_metric", "dis_f1_best")
        best_checkpoint_path = os.path.join(opt.save_dir, "model_best_{}.pth".format(best_metric))
        del trainer, optimizer, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        run_test_after_training(opt, best_checkpoint_path)

if __name__ == '__main__':
    opt = opts().parse()
    main(opt)
