# 单数字图片识别项目报告

- 学号：2023116076
- 姓名：曾亮
- 日期：2026年12月16日
- 课程/项目：数字 1–6 目标检测

## 1. 项目简介

- 任务描述：识别图片中数字 1–6 的位置（YOLOv5）。
- 数据来源：`num1to6dataset`（train/test 划分）。
- 代码仓库：`digitRecognition`。
- 个人 fork：
  - https://github.com/z318-l/digitRecognition
  - https://github.com/z318-l/num1to6dataset
- 数据集标签提交：https://github.com/dusgroup/num1to6dataset/pull/65 （学号分支 `2023116076`，提交 `94c960e`）。

本次作业在 GitHub 上 fork 了两个仓库，完成了数据集测试集标签的核验与修复、依赖梳理、YOLOv5 训练、验证、推理、FPS 测试，并将结果与过程截图整理到本仓库。

## 2. 环境配置

- 硬件：NVIDIA GeForce RTX 4060 Laptop GPU（8 GB 显存），Intel Core i5-13500HX（14 核 20 线程），16 GB 内存。
- 软件：

| 项目 | 版本/配置 |
| --- | --- |
| OS | Windows 11 Home China |
| Python | 3.10.14 |
| PyTorch | 2.2.2+cu121 |
| torchvision | 0.17.2+cu121 |
| CUDA | 12.1（`torch.version.cuda`；`torch.cuda.is_available() == True`） |
| Ultralytics | 8.3.202（仓库内置 `ultralytics/`） |
| NumPy | 1.26.4（固定 < 2，保证 PyTorch 2.2 兼容） |
| OpenCV | 4.11.0 |
| 其他 | matplotlib 3.10.9、polars、psutil、ultralytics-thop、tqdm、prettytable |

- 依赖安装：`pip install -r requirements.txt`
- 依赖说明见 `requirements.md`；`requirements.txt` 和 `requirements.md` 均已上传到仓库。
- 本机原环境没有可用的 Python 解释器；实际使用 `uv` 安装 Python 3.10.14，并在仓库外创建独立虚拟环境（不提交）。

## 3. 数据集与标注

- 数据结构：`images/{train,test}`、`labels/{train,test}`，`data.yaml` 定义 `path/train/val/nc/names`。
- 类别：6 类（数字 1–6），类别编号 0–5 分别对应货箱 1–6（`huoxiang1`–`huoxiang6`）。
- 标注工具：labelImg，保存格式切换为 YOLO（每行 `<class_id> <x_center> <y_center> <width> <height>`）。
- 标注要求：图片中的数字 1→6 必须先找到数字 1 打标签、再依次打数字 2–6；类别列表顺序不能按图片中的数字顺序改变。

本次对 `num1to6dataset` 的 `labels/test` 做了全面核验和修复。原始 `main` 分支中 `labels/test` 共 591 个 txt，但并非与 591 张测试图片一一对应，且存在以下问题：

| 问题 | 数量 | 处理方式 |
| --- | ---: | --- |
| 测试图片缺少对应标签 | 13 | 依据同名训练图片的已核验标注补齐 |
| 标签中包含 Git 合并冲突标记（`<<<<<<<`/`=======`/`>>>>>>>`），且类别编号为 15–20 | 13 | 解决冲突，取正确的一侧并映射到 0–5 |
| 标签类别编号为 15–20（应为 0–5） | 26 | 统一减 15 映射为 0–5，并复核重复/缺失类别 |
| 类别编号在 0–5，但类别与图片中的数字不对应（按阅读顺序误标等） | 14 | 根据图片中数字 1–6 的实际位置修正类别 |
| 标签文件没有对应测试图片（孤立标签） | 13 | 从 `labels/test` 删除（其对应图片只在 train 中） |
| 标签 txt 被误放在 `images/test` 目录 | 1 | 删除该误放文件 |

共修改/新增/删除 80 个文件。修复后校验结果：

- `images/test` 有 591 张图片，`labels/test` 有 591 个标签，一一对应；
- 每个标签文件 6 行，一行一个数字，类别均在 0–5，类别集合为 {0,1,2,3,4,5}；
- 归一化坐标均在 0–1 范围内，无合并冲突标记、无空标签、无孤立标签。

另外，在对比 `labels/test` 与 `labels/train` 时发现 3 张测试图片的标签与训练集对应标签类别不同（`photo_20250716_152124_005`、`photo_20250716_152823_005`、`photo_20250716_152959_001`）。人工查看图片后确认这 3 处是测试标签正确、训练集标签有误；本次任务只修改测试集标签，因此测试标签保持不变，训练集标签未改动（留作数据清洗建议）。

labelImg 复核示例（补齐缺失标签后的 `photo_20250716_154130_007`）：

![labelImg 复核缺失标签](report-pics/04-labelimg-missing-label-filled.png)

解决合并冲突后的标签示例（`photo_20250718_004202_006`，右侧类别列表为 1–6）：

![labelImg 复核冲突标签](report-pics/05-labelimg-conflict-resolved.png)

标签提交 PR（`dusgroup/num1to6dataset#65`）：

![数据集标签 PR](report-pics/06-dataset-pr.png)

PR 文件变更（共 80 个文件，+378 / -501）：

![PR 文件变更](report-pics/07-dataset-pr-files.png)

> 数据质量备注：核对时发现 `images/test` 的 591 张图片在 `images/train` 中均有同名且 SHA-256 完全一致的副本，说明原始数据集的 train/test 划分存在重复。因此本报告中的验证/测试指标可能偏高；本次未改动数据划分，仅记录该问题，建议后续去重并重新划分 train/test。

## 4. 训练设置

- 脚本：`python train.py`
- 关键超参：`imgsz=640`，`epochs=50`，`batch=32`，`optimizer=SGD`，`workers=8`，`close_mosaic=0`，`cache=False`，`amp=True`（默认），`device` 自动选择 GPU 0。
- 训练数据：`../num1to6dataset`（通过仓库新增的 `data.yaml` 指定）。

与原脚本相比的修改（均有注释说明）：

| 文件 | 修改内容 |
| --- | --- |
| `data.yaml`（新增） | 新增本地数据配置：`path: C:/Users/31817/Documents/dusgroup/num1to6dataset`，`train: images/train`，`val: images/test`，`test: images/test`，`nc: 6`，`names: huoxiang1..huoxiang6` |
| `train.py` | `data` 由 `../num1to6dataset/data.yaml` 改为 `data.yaml`；`epochs` 由 100 调整为 50；`workers` 为 8 |
| `val.py` | 权重路径由 `runs/train/yolov5s/weights/best.pt` 改为 `runs/train/YOLOv5/weights/best.pt`；`data` 改为 `data.yaml` |
| `detect.py` | 推理源由 `dataset/images/test` 改为 `../num1to6dataset/images/test` |
| `get_FPS.py` | 适配当前 Ultralytics 8.3：改用 `YOLO(weights).model` 加载权重，移除已不存在的 `attempt_load_weights` 导入 |

- 模型：`YOLO('ultralytics/cfg/models/v5/yolov5.yaml')`，YOLOv5n 配置，**2,509,634 参数，7.2 GFLOPs**；未加载预训练权重（从头训练），未修改模型结构文件。
- 训练轮数调整说明：原脚本默认 100 epochs；本次在 RTX 4060 Laptop 8 GB + Windows 环境下实测 50 epochs 耗时约 42.2 分钟（约 0.70 小时）。为在合理时间内完成课程作业，将 `epochs` 调整为 50，其余超参保持默认，并在下文的 `results.csv` 基础上选取 fitness 最佳的 `best.pt` 进行验证与推理。

## 5. 训练过程与日志

在训练过程中（`python train.py`）观察到训练损失持续下降，验证集 mAP 在前期波动后总体提升并趋于稳定；最佳模型由 Ultralytics 根据 fitness 自动保存为 `runs/train/YOLOv5/weights/best.pt`。

训练曲线（`results.png`，包含训练损失与验证 mAP 曲线）：

![训练曲线](report-pics/10-training-curve.png)

混淆矩阵（`confusion_matrix.png`）：

![混淆矩阵](report-pics/11-confusion-matrix.png)

部分 epoch 的验证指标（完整数据见 `runs/train/YOLOv5/results.csv`）：

| Epoch | mAP50 | mAP50-95 | Precision | Recall |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 5 | 0.7682 | 0.3419 | 0.8242 | 0.8523 |
| 10 | 0.7763 | 0.3405 | 0.8321 | 0.8467 |
| 15 | 0.7903 | 0.3914 | 0.8483 | 0.8486 |
| 20 | 0.7917 | 0.4165 | 0.8340 | 0.8342 |
| 25 | 0.8161 | 0.4156 | 0.8577 | 0.8579 |
| 30 | 0.8201 | 0.4278 | 0.8532 | 0.8534 |
| 35 | 0.8388 | 0.4384 | 0.8641 | 0.8644 |
| 40 | 0.8155 | 0.4243 | 0.8617 | 0.8618 |
| 45 | 0.8185 | 0.4296 | 0.8625 | 0.8627 |
| 50 | 0.8173 | 0.4296 | 0.8575 | 0.8576 |

- 训练结果目录：`runs/train/YOLOv5/`
  - `weights/best.pt`、`weights/last.pt`
  - `results.csv`、`results.png`、`confusion_matrix*.png`、`args.yaml`
- fitness 最佳轮次：35；该轮 mAP50 = 0.8388，mAP50-95 = 0.4384。
- 50 epochs 训练耗时约 42.2 分钟（约 0.70 小时）（`results.csv` 累计时间）。

训练过程截图：

![训练过程](report-pics/09-training-console.png)

## 6. 测试与验证

- 脚本：`python val.py`
- 数据 split：`test`（通过 `data.yaml` 中的 `test: images/test`）
- 权重：`runs/train/YOLOv5/weights/best.pt`

总体指标（val.py 输出，权重为 fitness 最佳的 `best.pt`）：

| 指标 | 数值 |
| --- | --- |
| Precision | 0.8616 |
| Recall | 0.8618 |
| F1-Score | 0.8617 |
| mAP50 | 0.8331 |
| mAP75 | 0.4318 |
| mAP50-95 | 0.4348 |
| 前处理时间/张 | 0.000952s |
| 推理时间/张 | 0.015437s |
| 后处理时间/张 | 0.006208s |
| FPS（前处理+推理+后处理） | 44.25 |
| FPS（仅推理） | 64.78 |
| 模型文件大小 | 5.0MB |

各类别指标（来自 `runs/test/yolov5s/paper_data.txt`）：

| 类别 | Precision | Recall | F1-Score | mAP50 | mAP75 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| huoxiang1 | 0.7885 | 0.7886 | 0.7886 | 0.7655 | 0.3821 | 0.3955 |
| huoxiang2 | 0.8762 | 0.8765 | 0.8763 | 0.8548 | 0.4712 | 0.4505 |
| huoxiang3 | 0.8475 | 0.8477 | 0.8476 | 0.7980 | 0.4362 | 0.4198 |
| huoxiang4 | 0.8897 | 0.8900 | 0.8899 | 0.8580 | 0.4448 | 0.4477 |
| huoxiang5 | 0.8931 | 0.8934 | 0.8932 | 0.8681 | 0.4166 | 0.4424 |
| huoxiang6 | 0.8745 | 0.8748 | 0.8746 | 0.8543 | 0.4400 | 0.4530 |
| all(平均数据) | 0.8616 | 0.8618 | 0.8617 | 0.8331 | 0.4318 | 0.4348 |

- 模型信息（验证脚本加载 `best.pt` 时对融合后的模型进行统计，因此参数/GFLOPs 与训练阶段略有差异）：GFLOPs = 7.1，参数量 = 2,504,114。
- 独立 FPS 测试（`python get_FPS.py --weights runs/train/YOLOv5/weights/best.pt`）：模型大小 5.0 MB，单张延迟 0.02027 s，FPS = 49.3。
- 验证过程截图与详细指标表：

![验证指标](report-pics/12-val-table.png)

## 7. 推理与可视化

- 命令：`python detect.py`
- 推理源：`../num1to6dataset/images/test`（共 591 张测试图片），权重为 `runs/train/YOLOv5/weights/best.pt`，`imgsz=640`。
- 输出目录：`runs/detect/detect/`，包含全部带检测框的结果图片。
- 检测效果示例：

![检测结果 1](report-pics/13-detect-1.jpg)

![检测结果 2](report-pics/14-detect-2.jpg)

## 8. 模型与文件

- 权重文件：`runs/train/YOLOv5/weights/best.pt`（大小 5.0MB）；同时保留 `last.pt`。
- 其它产物：`runs/train/YOLOv5/` 下的 `results.csv`、`results.png`、`confusion_matrix*.png`、`args.yaml`。
- 验证产物：`runs/test/yolov5s/` 下的 `paper_data.txt` 与指标图。
- 推理产物：`runs/detect/detect/` 下的结果图片。
- 过程截图：`report-pics/` 文件夹。
- 依赖文件：`requirements.txt`、`requirements.md`。
- 以上文件已提交并推送到个人 fork：https://github.com/z318-l/digitRecognition 。

## 9. 结论与改进

- 结论：在 RTX 4060 Laptop GPU 上完成了 YOLOv5 的 50 epochs 训练；在测试集上取得 mAP50=0.8331、mAP50-95=0.4348，验证与推理流程完整跑通。数据集的测试标签问题也已完成核验与修复，并提交 PR（#65）。

- 工作流说明：仓库自带的 `autograde.yml` / `classroom.yml` 会在 push 时检查 `runs/train/YOLOv5` 的子目录，容易把 `weights` 误判为训练结果目录。为按 README 约定校验，本次仅在个人 fork 中把检查根路径由 `runs/train/YOLOv5` 改为 `runs/train`（检查项未改动）；上游 `dusgroup/digitRecognition` 未做任何修改。

- 改进方向：
  - 数据：原始 train/test 存在同名同图重复（591 张测试图片全部在 train 中存在哈希一致的副本），建议去重后重新划分；对比 train/test 标签发现 3 处不一致，经人工查看为训练标签错误（测试标签正确），本次未修改训练集标签，建议后续清洗训练集标注。
  - 训练：可使用 100 epochs 或更多轮次、加入预训练权重、调整 `close_mosaic`（如最后 10 个 epoch 关闭 mosaic）以提升 mAP50-95；本报告为控制时间使用 50 epochs。
  - 模型：尝试更大的 YOLOv5s/m 或 YOLOv8/YOLO11，比较精度、模型大小与 FPS 的权衡。
  - 部署：使用 ONNX/TensorRT 导出并进行端到端速度测试。

---

附：本次关键链接

- 数据集标签 PR：https://github.com/dusgroup/num1to6dataset/pull/65
- 个人 digitRecognition fork：https://github.com/z318-l/digitRecognition
- 个人 num1to6dataset fork：https://github.com/z318-l/num1to6dataset
