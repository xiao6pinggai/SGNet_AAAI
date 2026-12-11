import os
from pathlib import Path

from lib.dataset.dataset_factory import get_dataset
from lib.test_utils.test import create_test_model, test
from lib.utils1.opts import opts


def main():
    options = opts()
    options.parser.add_argument(
        '--check_checkpoint', action='store_true',
        help='strictly load on CPU using the test resolution, without reading data or running forward',
    )
    opt = options.parse()
    if not opt.load_model:
        options.parser.error('--load_model must point to a checkpoint')
    model_path = Path(opt.load_model).expanduser().resolve()

    if opt.check_checkpoint:
        dataset = get_dataset(opt)
        create_test_model(opt, dataset, dataset.test_resolution, model_path)
        return

    os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpus_str
    opt.save_results_dir = str(Path(opt.save_dir) / f'{opt.datasetname}_{opt.data_mode}' / opt.model_name / 'inference')
    results_name = f'results_{model_path.stem}'
    print(f'Results: {Path(opt.save_results_dir) / results_name}')
    test(opt, 'test', str(model_path), opt.show_results, results_name, save_mat=True)


if __name__ == '__main__':
    main()
