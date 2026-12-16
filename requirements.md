# 依赖说明

本项目使用仓库内置的 `ultralytics`（版本 8.3.202，位于 `ultralytics/` 目录），通过 Ultralytics API 训练 YOLOv5 检测模型。

## 运行环境

| 项目 | 实际使用配置 |
| --- | --- |
| 操作系统 | Windows 11 |
| Python | 3.10.14 |
| PyTorch | 2.2.2+cu121（CUDA 12.1） |
| torchvision | 0.17.2+cu121 |
| Ultralytics | 8.3.202（仓库内置） |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU（8 GB） |

## 依赖安装

推荐单独创建虚拟环境后执行：

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` 中已固定 torch/torchvision 的 CUDA 12.1 版本，并加入与当前显卡对应的索引地址；如果本机是其他 CUDA 版本，请参考 https://pytorch.org/get-started/locally/ 调整。`numpy` 固定为 1.26.4，以避免 PyTorch 2.2 与 NumPy 2.x 的兼容问题。

## 主要依赖及用途

| 依赖 | 用途 |
| --- | --- |
| torch / torchvision | 模型训练、验证与推理 |
| numpy / scipy | 数值计算、NMS 与评估统计 |
| opencv-python / pillow | 图像读取与可视化 |
| matplotlib | 训练曲线、混淆矩阵等结果图 |
| PyYAML | 读取 `data.yaml` 与模型配置 |
| polars | 结果数据处理与日志 |
| psutil | 系统资源监控 |
| ultralytics-thop | 模型 GFLOPs 统计 |
| tqdm / prettytable | 进度显示与 `val.py` 指标表格输出 |
| requests | 下载字体等辅助资源 |
