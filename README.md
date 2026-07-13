# Y-FFC-Net：基于Y型快速傅里叶卷积网络的高光去除

基于论文 [*Single Image Highlight Removal using a Y-shaped Fast Fourier Convolutional Network*](https://github.com/LianpoWang/Y-FFC) 的复现，面向高反光物体表面反射去除任务。

## 项目概述

在工业检测、自动驾驶、文物数字化等场景中，物体表面的高光反射（highlight / specular reflection）会严重干扰后续算法的判断。本项目复现了 Y-FFC-Net——一种 Y 型编码器-解码器架构，结合**快速傅里叶卷积（FFC）**与**注意力门控机制**，在频率域和空间域联合建模，将输入图像分解为反射层和无高光背景层。

核心思路：利用 YFFC 的 Y 型结构同时预测**梯度信息**与**反射分量**，FFC 模块在频域补充常规卷积难以捕获的全局纹理，注意力门控增强 skip connection 中的特征选择，最终实现端到端的高光去除。

## 项目结构

| 路径                                          | 说明                                                         |
| --------------------------------------------- | ------------------------------------------------------------ |
| `models/Y_FFC_Net.py`                         | Y-FFC 主干网络：VGG16 上下文编码器 → FFC 频域处理 → 梯度解码器 → 增强层 → 图像解码器 |
| `models/ffc.py`                               | FFC 基础模块：FourierUnit（频域 1×1 卷积 + IFFT）与 FFC（局部分支 + 全局频域分支） |
| `models/DCUNet.py`                            | 对比模型：DC-UNet（Dense Connection U-Net + ResPath）        |
| `models/HDRNet.py`                            | 对比模型：HDRNet（U-Net + 膨胀卷积 + 残差块）                |
| `utils/dataset.py`                            | PyTorch Dataset：载入配对的高光/正常 BMP 图像，支持多曝光中间监督 |
| `utils/metrics.py`                            | 评估指标：PSNR、SSIM、MAE、MSE、Depth-weighted MAE           |
| `scripts/train_YFFCNet.py`                    | 训练脚本：AMP 混合精度、多目标监督（主损失 + 辅助损失 + 亮度约束）、梯度裁剪 |
| `scripts/train_DCUNet.py` / `train_HDRNet.py` | 对比模型训练脚本                                             |
| `scripts/test_metrics.py`                     | 三模型全数据集对比评测，输出 `results/evaluation_results.csv` |
| `scripts/viz_compare.py`                      | 可视化对比：预测图、误差热力图、灰度直方图                   |
| `scripts/test_yffc.py` / `test_img.py`        | 单图推理测试脚本                                             |
| `scripts/viz_profile.py`                      | 灰度剖面分析（随机列像素强度曲线对比）                       |
| `scripts/viz_ppt.py`                          | PPT 展示用对比可视化                                         |
| `weights/`                                    | 训练好的模型权重（`.pth` 文件）                              |
| `results/`                                    | 评测结果输出目录                                             |

## 技术亮点

- **Y 型双解码器架构**：梯度解码器学习边缘先验，图像解码器融合梯度增强特征与上下文编码器特征，多层级注意力门控精准筛选有效信息
- **FFC 频域模块**：在中间特征层将特征图拆分为局部和全局两个通道，全局通道经 FFT → 频域 1×1 卷积 → IFFT 捕获长距离依赖
- **多曝光中间监督**：训练时不仅使用输入-目标的端到端监督，还引入不同曝光等级的中间监督信号，提升泛化能力
- **三损失联合优化**：L1 主损失 + 0.2× 辅助损失 + 0.02× 亮度约束，配合梯度裁剪与 AMP 稳定训练
- **多模型横向对比**：在同一数据集上复现并训练 DC-UNet、HDRNet，从 PSNR / SSIM / MAE / MSE / DepthMAE 五个维度量化对比

## 环境依赖

- Python 3.8+
- PyTorch >= 1.12（CUDA 推荐）
- torchvision
- OpenCV (cv2)
- Pillow
- NumPy
- Matplotlib
- Pandas

## 快速开始

### 1. 训练

```bash
python scripts/train_YFFCNet.py
```

默认参数：`batch_size=2`, `lr=1e-4`, `epochs=10`, AMP 开启。每 epoch 保存一次 checkpoint，最终权重保存为 `weights/yffc_final.pth`。

### 2. 对比模型训练

```bash
python scripts/train_DCUNet.py   # 训练 DC-UNet
python scripts/train_HDRNet.py   # 训练 HDRNet
```

### 3. 测试

```bash
python scripts/test_yffc.py   # 单图推理 + 可视化
```

### 4. 全数据集评测

```bash
python scripts/test_metrics.py
```

自动加载三个模型，在测试样本上计算 PSNR / SSIM / MAE / MSE / DepthMAE，输出 `results/evaluation_results.csv`。
