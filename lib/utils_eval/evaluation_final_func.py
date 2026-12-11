from pathlib import Path

import numpy as np
from scipy.io import loadmat

from lib.utils1.utils_eval import DetectionMetric, read_xml_boxes


_SCORE_FIELDS = ('recall', 'prec', 'f1', 'pd', 'fa_1', 'fa_2')


def eval_func_final(results_dir, data_dir, videos, xmlname, resolution, conf_ths, mode):
    results_dir = Path(results_dir)
    data_dir = Path(data_dir)
    threshold = 5 if mode == 'dis' else 0.5
    averages = {}
    for confidence in conf_ths:
        path = results_dir / f'reuslts_{mode}_{confidence:.2f}_F1.txt'
        with path.open('w', encoding='utf-8') as report:
            report.write(f'{results_dir}/(recall,precision,F1)\n{mode}\n')
            report.write(f'conf_thresh={confidence:.2f},thresh={threshold:.2f}\n')
            rows = []
            for video in videos:
                xml_dir = data_dir / video / xmlname
                annotation_files = list(xml_dir.iterdir())
                metric = DetectionMetric(mode, threshold)
                for xml_path in annotation_files:
                    if xml_path.suffix != '.xml':
                        continue
                    gt = read_xml_boxes(xml_path)
                    mat_path = results_dir / video / (xml_path.stem + '.mat')
                    det = np.empty((0, 4))
                    if mat_path.is_file():
                        payload = loadmat(mat_path)
                        det = payload['Detect_Result'] if 'Detect_Result' in payload else payload['A']
                        if det.shape[1] == 5:
                            # Use the scored prefix of the original Soft-NMS output.
                            det = det[:np.count_nonzero(det[:, -1] > confidence)]
                        else:
                            det[:, 2:4] += det[:, :2]
                    metric.update(gt, det)
                result = metric.get_result(resolution, len(annotation_files))
                row = [result[field] for field in _SCORE_FIELDS]
                rows.append(row)
                report.write(('&%s\t&%.3f\t&%.3f\t&%.3f\t&%.3f\t&%.3e\t&%.3e\n') % (video, *row))
            average = np.mean(rows, axis=0)
            report.write(('&%.3f\t&%.3f\t&%.3f\t&%.3f\t&%.3e\t&%.3e\n') % tuple(average))
            averages[confidence] = dict(zip(_SCORE_FIELDS, average))
    return averages
