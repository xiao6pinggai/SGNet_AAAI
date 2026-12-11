# SGNet

English | [中文](README.zh-CN.md)

SGNet training, inference, and distance-based F1 evaluation for VISO and SDM-Car. The Scan-then-Gaze Network takes a 10-frame clip as input and produces detections for every frame.

## Model

| Paper module | Implementation | Role |
|---|---|---|
| Scanning Rod Cell (SRC) | [`src.py`](lib/models/src.py) | Extracts dense features with a lightweight 3D U-Net. |
| Adaptive Coordinate Selection (ACS) | [`acs.py`](lib/models/acs.py) | Selects sparse coordinates from the SRC response. |
| Gazing Cone Cell (GCC) | [`gcc.py`](lib/models/gcc.py) | Refines the selected features with a sparse 3D U-Net. |
| Trajectory Aggregation Attention (TAA) | [`taa.py`](lib/models/taa.py) | Aggregates features along candidate short trajectories at three GCC scales. |

[`sgnet.py`](lib/models/sgnet.py) connects these modules and applies the sparse detection head.

## Environment

The reference environment is Linux with Python 3.8, PyTorch 2.0.0 with CUDA 11.8, and spconv 2.3.6. GPU training and inference require a compatible NVIDIA driver and a CUDA Toolkit installation with `nvcc`. Run these commands from the `SGNet_AAAI` root directory.

```bash
python -m pip install -r requirements.txt
(cd lib/external1 && python setup.py build_ext --inplace)
(cd lib/taa_topk_cuda && python setup.py build_ext --inplace)
```

The first extension provides Soft-NMS for post-processing. The second provides the CUDA Top-K operation used by trajectory aggregation attention (TAA). If the CUDA Toolkit is installed in a custom location, set `CUDA_HOME` before building.

## Datasets and checkpoints

VISO is the default dataset. The comments in `lib/utils1/opts.py` show the corresponding SDM-Car settings alongside the VISO defaults. Use `--datasetname sdm_car` to select the SDM-Car defaults and `--data_dir` to override the dataset root.

| Setting | VISO | SDM-Car |
|---|---|---|
| `--datasetname` | `rs_car_new` | `sdm_car` |
| Default dataset root | `/root/autodl-tmp/RsCarData_New_Part` | `/root/autodl-tmp/SDM-Car-New` |
| Training annotations | `annotations/train_mot_new.json` | `annotations/train_mot_new.json` |
| Test annotations | `annotations/test1024_mot_new.json` | `annotations/test_mot_new.json` |
| Test frames and evaluation annotations | `images/test1024/<video>/{img1,xml1new}/` | `images/test/<video>/{img1,xml1}/` |
| Training crop / inference size (height × width) | `256×256` / `1024×1024` | `320×320` / `1080×1920` |
| Detection `K` | 128 | 360 |
| Default local checkpoint | `weights/rs_car_new/model_best_dis_f1_best.pth` | `weights/sdm_car/model_best_dis_f1_best.pth` |

Each `file_name` in the training JSON is relative to the dataset root. The included checkpoints are from epoch 45 for VISO and epoch 40 for SDM-Car. The default `--load_model` path follows the selected dataset. Training initialized from these checkpoints starts at epoch 1. To resume training with optimizer state, use a `model_last.pth` checkpoint.

## Training and inference

The training commands use `--load_model ""` to start from scratch. If your SDM-Car data lives elsewhere, change the `--data_dir` path in both commands.

```bash
# VISO
python train.py --load_model "" --gpus 0
python test.py --gpus 0

# SDM-Car
python train.py --datasetname sdm_car --data_dir /root/autodl-tmp/SDM-Car-New --load_model "" --gpus 0
python test.py --datasetname sdm_car --data_dir /root/autodl-tmp/SDM-Car-New --gpus 0
```

The default training run uses Adam for 45 epochs, with a batch size of 8 and an effective initial learning rate of `0.002`. Evaluation matches detection centers within a 5-pixel distance threshold and averages F1 across videos. The best checkpoint is saved as `model_best_dis_f1_best.pth`.

Outputs go to `outputs/` by default. Inference writes JSON detections, per-frame MAT files, evaluation results, and timing logs. To run inference with a checkpoint you trained, pass `--load_model /path/to/model_best_dis_f1_best.pth`.

## Checkpoint verification

The loader translates the included checkpoints’ original parameter names to the current module names and checks every key and tensor shape. Newly saved checkpoints use the current names.

The checkpoint check builds the inference model and loads its weights strictly on CPU. It requires neither dataset files nor compiled local extensions.

```bash
python test.py --check_checkpoint
python test.py --datasetname sdm_car --check_checkpoint
```
