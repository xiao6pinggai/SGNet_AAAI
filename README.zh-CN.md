# SGNet

[English](README.md) | 中文

SGNet 的 VISO 和 SDM-Car 训练、推理及距离 F1 评测。模型一次输入 10 帧视频并输出逐帧检测结果。

## 模型结构

| 论文模块 | 代码 | 作用 |
|---|---|---|
| 扫描杆细胞（SRC） | [`src.py`](lib/models/src.py) | 用轻量 3D U-Net 提取稠密特征。 |
| 自适应坐标选择（ACS） | [`acs.py`](lib/models/acs.py) | 根据 SRC 响应选取稀疏坐标。 |
| 凝视锥细胞（GCC） | [`gcc.py`](lib/models/gcc.py) | 用稀疏 3D U-Net 细化所选坐标处的特征。 |
| 轨迹聚合注意力（TAA） | [`taa.py`](lib/models/taa.py) | 在 GCC 的三个尺度沿候选短轨迹聚合特征。 |

[`sgnet.py`](lib/models/sgnet.py) 串联这些模块，并使用稀疏检测头进行预测。

## 环境

参考环境为 Linux、Python 3.8、PyTorch 2.0.0 + CUDA 11.8、spconv 2.3.6。GPU 训推需要支持该 CUDA 版本的 NVIDIA 驱动和含 `nvcc` 的 CUDA Toolkit。以下命令从 `SGNet_AAAI` 根目录执行。

```bash
python -m pip install -r requirements.txt
(cd lib/external1 && python setup.py build_ext --inplace)
(cd lib/taa_topk_cuda && python setup.py build_ext --inplace)
```

编译两个扩展分别用于原有的 Soft-NMS 解码后处理和 TAA 的 CUDA Top-K。CUDA Toolkit 位于自定义位置时，编译前用 `CUDA_HOME` 指定路径。

## 数据和权重

默认数据集是 VISO。`lib/utils1/opts.py` 在 VISO 默认参数旁标出了 SDM-Car 的差异。`--datasetname sdm_car` 会切换整套数据集默认值，`--data_dir` 可覆盖数据根目录。

| | VISO | SDM-Car |
|---|---|---|
| `--datasetname` | `rs_car_new` | `sdm_car` |
| 默认数据根目录 | `/root/autodl-tmp/RsCarData_New_Part` | `/root/autodl-tmp/SDM-Car-New` |
| 训练标注 | `annotations/train_mot_new.json` | `annotations/train_mot_new.json` |
| 测试标注 | `annotations/test1024_mot_new.json` | `annotations/test_mot_new.json` |
| 测试视频及评测标注 | `images/test1024/<视频>/{img1,xml1new}/` | `images/test/<视频>/{img1,xml1}/` |
| 训练裁剪 / 推理尺寸（高 × 宽） | `256×256` / `1024×1024` | `320×320` / `1080×1920` |
| 检测 `K` | 128 | 360 |
| 默认本地权重 | `weights/rs_car_new/model_best_dis_f1_best.pth` | `weights/sdm_car/model_best_dis_f1_best.pth` |

训练图像通过训练 JSON 的 `file_name` 相对数据根目录定位。两份本地权重保留原文件内容，VISO 权重来自第 45 轮，SDM-Car 来自第 40 轮。默认的 `--load_model` 会随数据集选用相应权重。使用该权重初始化训练时从第 1 轮开始，使用包含优化器状态的 `model_last.pth` 可续训。

## 训练与推理

下面两条训练命令通过 `--load_model ""` 从头训练。SDM-Car 的实际数据位置与默认路径不同时，请修改命令中的 `--data_dir`。

```bash
# VISO
python train.py --load_model "" --gpus 0
python test.py --gpus 0

# SDM-Car
python train.py --datasetname sdm_car --data_dir /root/autodl-tmp/SDM-Car-New --load_model "" --gpus 0
python test.py --datasetname sdm_car --data_dir /root/autodl-tmp/SDM-Car-New --gpus 0
```

训练默认 45 轮、batch size 8、Adam，有效初始学习率为 `0.002`。验证以 5 像素中心距离匹配，计算逐视频平均 F1，最优权重保存为 `model_best_dis_f1_best.pth`。训练和推理输出默认写入 `outputs/`，推理生成 JSON、逐帧 MAT、评测和计时文本。推理自训练权重时传入 `--load_model /path/to/model_best_dis_f1_best.pth`。

## 检查权重

加载器会将附带权重的原参数名转换成现行模块名，并严格检查参数名称和形状。新保存的权重使用现行命名。

严格加载检查在 CPU 上构建与测试入口相同的模型，无需数据集或本地扩展编译。

```bash
python test.py --check_checkpoint
python test.py --datasetname sdm_car --check_checkpoint
```
