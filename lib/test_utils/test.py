import os
import time

import cv2
import numpy as np
import scipy.io as scio
import torch

from lib.dataset.dataset_factory import get_dataset
from lib.models.stNet import get_det_net, load_model
from lib.test_utils.process_img_dets import post_process, preprocess, process
from lib.test_utils.show_imgs import cv2_demo
from lib.utils_eval.evaluation_final_func import eval_func_final


def create_test_model(opt, dataset_class, resolution, model_path):
    heads = {'hm': dataset_class.num_classes, 'wh': 2}
    if opt.off_flag:
        heads['reg'] = 2
    model = get_det_net(heads, opt.model_name, resolution, opt.seqLen, opt)
    return load_model(model, model_path)


def test(opt, split, modelPath, show_flag, results_name, save_mat=False, DataVal=None):
    inference = opt.metric['inference']
    run_f1 = opt.metric['run_f1']
    save_json = opt.metric['save_json']
    save_mat = opt.metric.get('save_mat', save_mat)
    if inference and run_f1 and not save_mat:
        raise ValueError('Distance F1 evaluation requires save_mat=true during inference.')

    opt.device = torch.device('cuda' if opt.gpus[0] >= 0 else 'cpu')
    if DataVal is None:
        DataVal = get_dataset(opt)(opt, split)

    test_folder = 'test1024' if opt.datasetname == 'rs_car_new' else 'test'  # VISO / SDM-Car
    test_upper_path = os.path.join(opt.data_dir, 'images', test_folder, '')
    data_folder_list = sorted(
        name for name in os.listdir(test_upper_path)
        if '.' not in name and os.path.isdir(os.path.join(test_upper_path, name, 'img1'))
    )
    if not data_folder_list:
        raise FileNotFoundError(f'No test videos found under {test_upper_path}')
    results_dir = os.path.join(opt.save_results_dir, results_name)
    os.makedirs(results_dir, exist_ok=True)
    results_return = {}

    if inference:
        model = create_test_model(opt, DataVal, DataVal.resolution, modelPath).to(opt.device).eval()
        patch_len = opt.seqLen
        time_all = []
        preprocess_time_all = []
        results = {}
        if save_json:
            image_id_map = {}
            for info in DataVal.coco.dataset['images']:
                rel_path = info['file_name'].replace('\\', '/').lstrip('./')
                prefix = f'images/{test_folder}/'
                if rel_path.startswith(prefix):
                    rel_path = rel_path[len(prefix):]
                image_id_map[os.path.splitext(rel_path)[0]] = info['id']

        for folder_idx, video in enumerate(data_folder_list, 1):
            data_folder_path = os.path.join(test_upper_path, video, 'img1')
            img_list = sorted(name for name in os.listdir(data_folder_path) if name.endswith(('.jpg', '.png')))
            if not img_list:
                raise FileNotFoundError(f'No frames found under {data_folder_path}')
            patch_num = (len(img_list) + patch_len - 1) // patch_len
            if save_mat:
                save_mat_folder = os.path.join(results_dir, video)
                os.makedirs(save_mat_folder, exist_ok=True)

            for patch_idx in range(patch_num):
                # The original inference overlaps the last clip when needed.
                start = min(patch_idx * patch_len, max(0, len(img_list) - patch_len))
                patch_ims = img_list[start:start + patch_len]
                clip = patch_ims + [patch_ims[-1]] * (patch_len - len(patch_ims))
                patch_ims_path = [os.path.join(data_folder_path, name) for name in clip]
                time_start = time.time()
                meta, frames, image = preprocess(patch_ims_path, DataVal)
                input_batch = {'input': torch.from_numpy(image).to(opt.device)}
                time_start_forward = time.time()
                output, dets, forward_time = process(model, input_batch, opt.K)
                rets, dets_post = post_process(dets, meta, DataVal.num_classes)
                time_all.append(forward_time - time_start_forward)
                preprocess_time_all.append(time_start_forward - time_start)

                for idx, name in enumerate(patch_ims):
                    stem = os.path.splitext(name)[0]
                    ret = rets[idx]
                    if save_json:
                        image_id = image_id_map.get(f'{video}/img1/{stem}')
                        if image_id is None:
                            raise KeyError(f'Cannot find COCO image_id for {video}/img1/{name}')
                        results[image_id] = ret
                    if save_mat:
                        scio.savemat(os.path.join(save_mat_folder, stem + '.mat'), {'A': ret[1]})
                    if show_flag:
                        img = frames[idx].copy()
                        frame, _ = cv2_demo(img, dets_post[idx][1])
                        cv2.imshow('frame', frame)
                        cv2.imshow('hm', output['hm'][0, 0, idx].detach().cpu().numpy())
                        cv2.waitKey(5)
                del input_batch, output, dets
                if patch_idx % 50 == 0:
                    print(f'Video {folder_idx}/{len(data_folder_list)}, clip {patch_idx + 1}/{patch_num}')

        if show_flag:
            cv2.destroyAllWindows()
        if save_json:
            model_name = os.path.splitext(os.path.basename(modelPath))[0]
            DataVal.save_results(results, results_dir, model_name)

        forward_per_frame = float(np.mean(time_all) / patch_len)
        preprocess_per_frame = float(np.mean(preprocess_time_all) / patch_len)
        results_return.update({
            'total_time_mean': forward_per_frame,
            'frames_per_second': 1 / forward_per_frame,
            'forward_time_mean': forward_per_frame,
            'forward_frames_per_second': 1 / forward_per_frame,
            'total_preprocess_time_mean': preprocess_per_frame,
            'preprocess_frames_per_second': 1 / preprocess_per_frame,
        })
        with open(os.path.join(results_dir, 'time.txt'), 'w', encoding='utf-8') as file:
            file.write(f'forward_time_mean: {forward_per_frame:.4f}\t'
                       f'forward frames per second: {1 / forward_per_frame:.2f}\n')
            file.write(f'total_preprocess_time_mean: {preprocess_per_frame:.4f}\t'
                       f'preprocess frames per second: {1 / preprocess_per_frame:.2f}\n')
        del model
        if opt.device.type == 'cuda':
            torch.cuda.empty_cache()

    if run_f1:
        evaluation_videos = ('002', '003', '005', '006', '008', '009', '010')
        if opt.datasetname == 'sdm_car':
            evaluation_videos = data_folder_list
        for mode in opt.metric['f1_mode']:
            scores = eval_func_final(
                results_dir, test_upper_path, evaluation_videos, opt.xmlname,
                DataVal.resolution, opt.eval_conf_thresholds, mode,
            )
            for conf, average in scores.items():
                prefix = f'{mode}_conf_{conf:.2f}_avg_'
                for key in ('recall', 'prec', 'f1'):
                    results_return[prefix + key] = average[key]
            results_return[f'{mode}_f1_best'] = max(average['f1'] for average in scores.values())
    with open(os.path.join(results_dir, 'results_tol.txt'), 'w', encoding='utf-8') as file:
        file.write(results_name + '\n')
        for name, value in results_return.items():
            file.write(f'{name}: {value:.5f}\n')
    return results_return
