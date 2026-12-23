# 人工智能图像识别实践报告

- 学号：2023116076
- 姓名：曾亮
- 日期：2026年12月23日
- 课程/项目：人工智能图像识别实践
- 项目一仓库：https://github.com/z318-l/digitRecognition
- 项目二仓库：https://github.com/z318-l/num1to6dataset

---

## 1. 实践目的

本实践以图像中数字 1–6 的识别为任务，既包括数字类别的离散变量识别，也包括数字位置、中心坐标与边界框尺寸的连续变量识别。通过数据标注、Git/GitHub 协作、模型训练与评价以及性能改善尝试，达到以下目的：

- 了解图像数据集构建与人工标注的流程，掌握 YOLO 标注格式及各字段含义；
- 掌握 Fork、git clone、git branch、git checkout、git status、git add、git commit、git push、git pull 和 Pull Request 等 Git/GitHub 基本操作；
- 理解 Precision、Recall、F1、IoU、mAP50、mAP50-95 等评价指标，能够结合训练损失、混淆矩阵、实际检测图和定位误差分析模型表现；
- 能够分析影响识别效果的因素，提出改善方案并开展实际尝试，在同一批评价数据上比较改善前后的结果，并分析其有效性或局限性。

本报告涉及两个个人 GitHub 仓库：项目一 digitRecognition（https://github.com/z318-l/digitRecognition）用于模型训练、验证、推理和报告；项目二 num1to6dataset（https://github.com/z318-l/num1to6dataset）用于数据集、测试集标签核验以及后续的 YOLOv8n 训练、测试和预测流程。

本报告按照作业说明建议的六个部分组织，所有图片、命令输出、指标和实验数据均来自实际执行；原报告中已有的过程图片均予保留，并补充了作业要求的定位误差、典型错误案例、Git 命令记录和改善结果对比。

## 2. 数据标注过程与结果

### 2.1 数据集与 YOLO 标签格式

数据来自 num1to6dataset。训练集有 4151 张图像，测试集有 591 张图像；图像中的目标为货箱上的数字 1–6。数据配置 data.yaml 将类别 0–5 依次对应为 huoxiang1–huoxiang6，即数字 1–6。训练集共约 2.2 万个标注框，六个类别各约 3670 个，分布基本均衡；测试集每张图像标注 6 个数字，共 591×6 = 3546 个目标框。

标注工具为 LabelImg。标签保存为 YOLO 格式的 txt 文件，每行对应一个目标，字段为 class_id、x_center、y_center、width、height；后四个坐标均为相对于图像宽、高的归一化数值，取值范围为 0–1，具体含义如下：

| 字段 | 含义 | 示例 |
| --- | --- | --- |
| class_id | 类别索引，0–5 分别对应数字 1–6 | 4 → 数字 5 |
| x_center | 目标中心点横坐标 / 图像宽度 | 0.197656 |
| y_center | 目标中心点纵坐标 / 图像高度 | 0.535417 |
| width | 边界框宽度 / 图像宽度 | 0.035937 |
| height | 边界框高度 / 图像高度 | 0.050000 |

例如，若图像宽度为 W、高度为 H，则边界框左上角和右下角的像素坐标可由 x1=(x_center−width/2)×W、y1=(y_center−height/2)×H、x2=(x_center+width/2)×W、y2=(y_center+height/2)×H 计算。标签文件只保存人工标注真值，不包含预测置信度；预测框的置信度由模型推理产生。

以 photo_20250716_154130_007.jpg 为例，其完整标签文件如下（共 6 行，分别对应图像中的 6 个目标）：

```text
4 0.197656 0.535417 0.035937 0.050000
0 0.495312 0.536458 0.034375 0.047917
3 0.793750 0.533333 0.040625 0.050000
5 0.211719 0.759375 0.039062 0.052083
1 0.498437 0.756250 0.040625 0.050000
2 0.789062 0.760417 0.037500 0.050000
```

![photo_20250716_154130_007.jpg 的标签文件内容](report-pics/label-file-content.png)

*图 1  photo_20250716_154130_007.jpg 的标签文件内容*

### 2.2 逐张核验与修复过程

本次操作原本拟在 images/test 上逐张创建标签。检查发现，上游 main 的 labels/test 已经存在大量前人提交的标签，但存在合并冲突、类别编号错误、与图片数字不匹配、孤立标签和缺失标签等问题。因此，本次工作采用“程序化检查 + 逐张对照图片 + LabelImg 复核”的方式完成测试集标签的核验、补齐和修正，并提交 Pull Request。

合并冲突文件的典型片段及修复后的片段如下。冲突文件同时包含 Updated upstream 与 Stashed changes 两侧内容，且类别编号 15–20 不是合法类别；修复后类别统一映射到 0–5，每行只保留一个目标：

```text
修复前（片段）:
<<<<<<< Updated upstream
1 0.483594 0.253125 0.057813 0.075000
...
=======
15 0.202344 0.242188 0.054688 0.084375
...
>>>>>>> Stashed changes

修复后（片段）:
0 0.201563 0.239063 0.031250 0.071875
1 0.480469 0.243750 0.035937 0.075000
2 0.754687 0.250000 0.031250 0.081250
...
```

| 发现的问题 | 数量 | 处理方式 |
| --- | --- | --- |
| 测试图片缺少对应标签 | 13 | 按同名训练图片的已核验标注补齐 |
| 标签中带 Git 合并冲突标记，类别编号为 15–20 | 13 | 解决冲突，取正确一侧并映射到 0–5 |
| 标签类别编号为 15–20（应为 0–5） | 26 | 统一映射为 0–5，并复核重复/缺失类别 |
| 类别在 0–5，但与图片中的数字不对应（按阅读顺序误标等） | 14 | 根据图片中数字 1–6 的实际位置修正类别 |
| 没有对应测试图片的孤立标签 | 13 | 从 labels/test 删除（其图片只在 train 中） |
| 标签 txt 误放在 images/test | 1 | 删除误放文件 |

使用 LabelImg 对修复后的两个典型图片进行复核，结果如下。两张图右侧分别显示数字 1–6 的类别列表，标签位置与图像中的数字位置一致。

![LabelImg 复核：补齐缺失标签后的 photo_20250716_154130_007](report-pics/04-labelimg-missing-label-filled.png)

*图 2  LabelImg 复核：补齐缺失标签后的 photo_20250716_154130_007*

![LabelImg 复核：解决合并冲突后的 photo_20250718_004202_006（右侧标签列表为 1–6）](report-pics/05-labelimg-conflict-resolved.png)

*图 3  LabelImg 复核：解决合并冲突后的 photo_20250718_004202_006（右侧标签列表为 1–6）*

合计修改、新增、删除 80 个文件。最终对测试集做全量复检：591 张测试图片对应 591 个标签文件，每个标签 6 行，类别均在 0–5 且类别集合为 {0,1,2,3,4,5}，归一化坐标合法，无合并冲突、无空标签、无孤立标签；运行 validate_dataset.py 对训练集和测试集全部 4742 个标签检查，4742 个有效、0 个标签问题。

### 2.3 标注结果提交与数据质量发现

标签修复提交到学号分支 2023116076，提交信息为“2023116076, 图片标签”，提交哈希 94c960e；通过 PR #65 提交到上游 dusgroup/num1to6dataset。PR 页面和文件变更如下，共 80 个文件、+378 / -501；截至本报告编写时 PR 仍为 open 状态，等待上游审核合并。

![数据集标签 PR（dusgroup/num1to6dataset #65）](report-pics/06-dataset-pr.png)

*图 4  数据集标签 PR（dusgroup/num1to6dataset #65）*

![PR 文件变更：80 个文件，+378 / -501](report-pics/07-dataset-pr-files.png)

*图 5  PR 文件变更：80 个文件，+378 / -501*

核验中还发现以下数据质量问题，记录如下供后续处理：images/test 的 591 张图片与 images/train 中同名图片的 SHA-256 完全一致；对比 train/test 标签发现 3 处训练集标签类别与测试标签不一致（photo_20250716_152124_005、photo_20250716_152823_005、photo_20250716_152959_001，人工查看后确认测试标签正确、训练标签有误）。本次任务只修改测试集标签，因此未改动训练集标签和数据划分；这些问题会在后续模型评价与改进章节中说明其影响。

## 3. Git 及 GitHub 操作过程

### 3.1 仓库 Fork 与 SSH 认证

在 GitHub 上将两个上游仓库 Fork 到个人账号 z318-l，并在本地用 HTTPS 将仓库克隆到工作目录。两个仓库的默认分支均为 main。个人 fork 分别为：

- digitRecognition：https://github.com/z318-l/digitRecognition
- num1to6dataset：https://github.com/z318-l/num1to6dataset

GitHub 账号还完成 SSH 公钥配置：在 Settings → SSH and GPG keys 中添加本机 id_ed25519 公钥（名称为“我的电脑”），页面显示“已成功添加密钥”。本次本地推送使用 HTTPS + 凭据管理器完成认证，未把令牌写入仓库。

![个人账号下的两个 fork 仓库](report-pics/00-github-forked-repos.png)

*图 6  个人账号下的两个 fork 仓库*

![两个仓库的 fork 页面 左](report-pics/01-fork-digitRecognition.png)

![两个仓库的 fork 页面 右](report-pics/02-fork-num1to6dataset.png)

*图 7  两个仓库的 fork 页面*

![GitHub SSH 公钥已添加](report-pics/03-ssh-key.jpg)

*图 8  GitHub SSH 公钥已添加*

### 3.2 Git 常用命令及其作用

本次实践使用的主要 Git 命令及作用如下表。表中的命令在本次仓库操作中均有使用；其中状态、分支、远程和提交记录的实际执行结果见后文截图。

| 命令 | 作用及本次实际使用 |
| --- | --- |
| Fork（GitHub 网页） | 在服务器端复制上游仓库，形成个人远程仓库；分别对 digitRecognition 和 num1to6dataset 执行。 |
| git clone <url> | 把个人 fork 或上游仓库下载到本地，建立工作副本。 |
| git branch <name> | 创建分支；数据集标签任务以学号 2023116076 创建分支。 |
| git checkout <branch> | 切换到指定分支；在 2023116076 分支上核验、提交 labels/test。 |
| git status | 查看工作区、暂存区及与远程分支的差异；截图显示 main 与 origin/main 同步。 |
| git add | 把修改/新增的文件加入暂存区；本次包括 labels/test、report.md、report-pics 和训练/报告结果。 |
| git commit -m "..." | 把暂存区变化写入本地版本历史；标签提交为 94c960e，训练结果提交为 8b0d64c，digitRecognition 结果提交为 3320e20、b3096ec。 |
| git push origin <branch> | 把本地提交上传到个人 fork；本次分别推送 main 和学号分支。 |
| git pull | 从远程获取更新并与本地合并；用于在后续操作前同步上游/远程历史。 |
| git log --oneline --decorate | 查看提交历史、提交哈希和分支指向；截图用于证明提交记录。 |
| Pull Request | 在 GitHub 上请求把学号分支合并到上游 main，并记录审核与合并过程；本次数据集标签 PR 为 #65。 |

num1to6dataset 仓库当前有 main 和 2023116076 两个分支；2023116076 指向标签修复提交 94c960e，main 已包含训练脚本、测试结果和文档提交。实际执行 git branch -a、git status --short --branch、git remote -v 和 git log 的结果如下：

![num1to6dataset 的分支、远程与提交记录](report-pics/git-commands-num1to6dataset.png)

*图 9  num1to6dataset 的分支、远程与提交记录*

在整理本报告时，digitRecognition 的新报告和新增图片通过 git add、git commit、git push 提交到 main；命令执行及最终状态如下。

![digitRecognition 报告更新的 git add / commit / push 记录](report-pics/git-commands-digitRecognition.png)

*图 10  digitRecognition 报告更新的 git add / commit / push 记录*

本次主要提交记录包括：digitRecognition 的 3320e20（YOLOv5 训练结果与报告）、b3096ec（添加推送后仓库截图）以及本次报告修订提交 962ddad（按作业要求重写报告并补充识别分析）；num1to6dataset 的 94c960e（测试集标签修复）、8b0d64c（YOLOv8n 训练脚本与结果）和 04ba0fa（补充 report-pics 截图）。上述提交分别对应训练结果、报告文档、标签修复和补充图片；本报告及新增分析图也通过 Git 提交到 fork。

### 3.3 GitHub 仓库、提交记录与自动检查

GitHub 仓库页面显示了主要提交和分支状态。num1to6dataset 的学号分支 2023116076 与标签 PR #65 对应；标签 PR 详情和 80 个文件的变更见第 2.3 节。digitRecognition 的 main 分支显示 YOLOv5 训练结果、报告及后续截图提交。

![num1to6dataset 的学号分支 2023116076](report-pics/08-dataset-branch.png)

*图 11  num1to6dataset 的学号分支 2023116076*

![digitRecognition fork 推送后的仓库页面](report-pics/16-fork-after-push.png)

*图 12  digitRecognition fork 推送后的仓库页面*

![num1to6dataset fork 推送后的 main 页面](report-pics/dataset-github-main.png)

*图 13  num1to6dataset fork 推送后的 main 页面*

两个仓库均包含 GitHub Actions 自动检查工作流。digitRecognition 的 .github/workflows/autograde.yml 在 push 时校验 requirements.md、report.md、runs/train/YOLOv5（best.pt、混淆矩阵、results.csv、results.png、args.yaml）和 runs/detect 输出图片。原工作流把 runs/train/YOLOv5 当作根目录再遍历其子目录，会把 weights 目录误判为训练结果目录；本次仅在个人 fork 中把检查根路径修正为 runs/train，检查项保持不变，没有改动上游 dusgroup 仓库。该修复亦通过 Git 提交并推送到个人 fork。

## 4. 模型训练与识别结果分析

### 4.1 数据、任务与环境

模型训练使用 num1to6dataset 的 images/train（4151 张）和 labels/train；测试使用 images/test（591 张）和 labels/test。每个测试图像包含 6 个数字，测试集共 3546 个目标框；训练集共约 22041 个标注框，六个类别各约 3670 个，类别分布基本均衡。

需要先说明数据质量对评价的影响：images/test 的 591 张图片在 images/train 中均有同名同内容副本；同时仓库 data.yaml 的 val 指向 images/test（仓库默认配置）。这意味着训练过程中的模型选择和最终测试共享了测试图像，且测试目标在训练集中存在重复。本报告沿用仓库已有的训练配置，因此所有测试指标应理解为在现有数据划分下的实验记录，而不是严格独立的泛化性能评估；这一点在 5.4 节会进一步说明。

| 项目 | 实际配置 |
| --- | --- |
| 操作系统 | Windows 11 Home China（10.0.26300） |
| CPU / 内存 | Intel Core i5-13500HX（14 核 20 线程）/ 16 GB |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU，8 GB 显存 |
| Python | 3.10.14（使用 uv 安装并创建独立虚拟环境） |
| PyTorch / CUDA | 2.2.2+cu121；CUDA 12.1；torch.cuda.is_available() = True |
| torchvision | 0.17.2+cu121 |
| Ultralytics | 8.3.202（digitRecognition 使用仓库内置 ultralytics/；num1to6dataset 使用同一虚拟环境中的 ultralytics） |
| NumPy / OpenCV | 1.26.4 / 4.11.0 |
| Matplotlib | 3.10.9 |
| 依赖文件 | requirements.txt、requirements.md（均已提交到 digitRecognition） |

![训练环境检查（Python、PyTorch、CUDA、Ultralytics 与 GPU）](report-pics/18-env-check.png)

*图 14  训练环境检查（Python、PyTorch、CUDA、Ultralytics 与 GPU）*

### 4.2 模型结构、训练设置与训练过程

项目一的基线模型为 YOLOv5n（仓库配置 ultralytics/cfg/models/v5/yolov5.yaml），未加载预训练权重，从头训练；训练阶段参数为 2,509,634，模型规模为 7.2 GFLOPs。训练在 data.yaml 上进行，超参数为：imgsz=640、epochs=50、batch=32、optimizer=SGD、workers=8、device=GPU 0；训练耗时约 42.2 分钟。

为把仓库脚本适配到本地环境，对以下文件进行了修改：

| 文件 | 修改内容 |
| --- | --- |
| data.yaml（新增） | path 指向本地 num1to6dataset；train: images/train；val/test: images/test；nc: 6；names: huoxiang1..huoxiang6 |
| train.py | data 改为 data.yaml；epochs 由 100 调整为 50；workers 为 8 |
| val.py | 权重路径改为 runs/train/YOLOv5/weights/best.pt；data 改为 data.yaml |
| detect.py | 推理源改为 ../num1to6dataset/images/test |
| get_FPS.py | 适配 Ultralytics 8.3：改用 YOLO(weights).model 加载权重，移除 attempt_load_weights 导入 |

![YOLOv5n 训练过程（PowerShell 控制台）](report-pics/09-training-console.png)

*图 15  YOLOv5n 训练过程（PowerShell 控制台）*

![YOLOv5n 训练曲线 results.png（损失与验证指标）](report-pics/10-training-curve.png)

*图 16  YOLOv5n 训练曲线 results.png（损失与验证指标）*

训练日志中若干 epoch 的损失和验证指标如下（完整数据见 runs/train/YOLOv5/results.csv；val 列来自 images/test，即仓库 data.yaml 的 val）。

| Epoch | train box | train cls | train dfl | val box | val cls | val dfl | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 4.48693 | 5.9512 | 3.14198 | 3.28879 | 4.04983 | 1.80418 | 0 | 0 |
| 5 | 1.73268 | 0.87807 | 1.15301 | 1.99167 | 0.97706 | 1.37004 | 0.76823 | 0.34195 |
| 10 | 1.62178 | 0.70443 | 1.09575 | 1.98345 | 0.85245 | 1.33147 | 0.77629 | 0.34053 |
| 20 | 1.5827 | 0.63902 | 1.0795 | 1.9669 | 0.6994 | 1.35777 | 0.79166 | 0.41654 |
| 30 | 1.55326 | 0.60406 | 1.0732 | 1.90951 | 0.69847 | 1.32758 | 0.82007 | 0.42783 |
| 35 | 1.54245 | 0.59149 | 1.06914 | 1.91141 | 0.67987 | 1.32446 | 0.83881 | 0.43836 |
| 40 | 1.52738 | 0.57595 | 1.06529 | 1.91702 | 0.65755 | 1.33534 | 0.81546 | 0.42428 |
| 50 | 1.51577 | 0.55655 | 1.0528 | 1.92058 | 0.65685 | 1.34649 | 0.81725 | 0.42956 |

从损失趋势看，训练初期 box、cls、dfl 损失分别约为 4.49、5.95、3.14，到第 50 epoch 降至 1.52、0.56、1.05；验证 box 损失从 3.29 降至 1.92，验证 cls 损失从 4.05 降至 0.66，验证 dfl 损失从 1.80 降至 1.35。损失整体下降，说明模型学到了有效的特征；但验证损失并非单调下降，mAP 在第 35 epoch 达到该次训练的 fitness 最佳（mAP50 = 0.83881，mAP50-95 = 0.43836），之后在 0.815–0.819 左右波动，出现了平台期和一定程度的泛化波动。

Ultralytics 按 fitness（0.1×mAP50 + 0.9×mAP50-95）自动保存 best.pt。训练日志中的最佳轮次为第 35 epoch；随后用 val.py 加载 best.pt 在 test split 上完成最终评价，得到下文的验证指标。

### 4.3 评价指标、整体识别效果与类别分析

为避免只看单一数字，先说明本报告使用的指标：

- TP、FP、FN：在给定 IoU 阈值下，预测框与人工框匹配且类别正确为 TP；无匹配预测为 FP；未被匹配的人工框为 FN。
- Precision = TP/(TP+FP)，表示预测为正的目标中有多少是正确的；Recall = TP/(TP+FN)，表示真实目标中有多少被检出；F1 = 2PR/(P+R)。
- IoU 是预测框与人工框的交集面积与并集面积之比；通常以 IoU≥0.5 判断一次位置匹配。
- AP 是某一类别在 Precision–Recall 曲线下的面积；mAP 是各类别 AP 的平均值。mAP50 只要求在 IoU=0.5 下检测正确，mAP50-95 则在 IoU=0.5:0.05:0.95 的多个阈值上取平均，对边界框定位质量要求更高。

基线 YOLOv5n 使用 val.py 在 test split 上加载 best.pt 后得到整体指标如下：

| 指标 | 数值 |
| --- | --- |
| Precision | 0.8616 |
| Recall | 0.8618 |
| F1-Score | 0.8617 |
| mAP50 | 0.8331 |
| mAP75 | 0.4318 |
| mAP50-95 | 0.4348 |
| 独立 FPS 测试（get_FPS.py） | 49.3 FPS（模型 5.0 MB） |

各类别的指标如下：

| Class | Precision | Recall | F1 | mAP50 | mAP75 | mAP50-95 |
| --- | --- | --- | --- | --- | --- | --- |
| huoxiang1 | 0.7885 | 0.7886 | 0.7886 | 0.7655 | 0.3821 | 0.3955 |
| huoxiang2 | 0.8762 | 0.8765 | 0.8763 | 0.8548 | 0.4712 | 0.4505 |
| huoxiang3 | 0.8475 | 0.8477 | 0.8476 | 0.7980 | 0.4362 | 0.4198 |
| huoxiang4 | 0.8897 | 0.8900 | 0.8899 | 0.8580 | 0.4448 | 0.4477 |
| huoxiang5 | 0.8931 | 0.8934 | 0.8932 | 0.8681 | 0.4166 | 0.4424 |
| huoxiang6 | 0.8745 | 0.8748 | 0.8746 | 0.8543 | 0.4400 | 0.4530 |
| all(平均数据) | 0.8616 | 0.8618 | 0.8617 | 0.8331 | 0.4318 | 0.4348 |

![YOLOv5n 混淆矩阵 confusion_matrix.png](report-pics/11-confusion-matrix.png)

*图 17  YOLOv5n 混淆矩阵 confusion_matrix.png*

![val.py 输出的模型信息与各类别指标表](report-pics/12-val-table.png)

*图 18  val.py 输出的模型信息与各类别指标表*

![测试集检测结果示例（左、右各一张） 左](report-pics/13-detect-1.jpg)

![测试集检测结果示例（左、右各一张） 右](report-pics/14-detect-2.jpg)

*图 19  测试集检测结果示例（左、右各一张）*

从整体结果看，Precision 与 Recall 都在 0.86 左右，F1 为 0.8617；mAP50 为 0.8331，而 mAP50-95 仅 0.4348。两者相差较大，说明在 IoU≥0.5 时模型能识别大部分目标，但边界框与人工框在更严格的 IoU 阈值下仍有较明显的定位差异。类别层面，huoxiang1（数字 1）的 mAP50 最低（0.7655），huoxiang4 和 huoxiang5 相对较高（0.8580 和 0.8681）；这种差异提示不同数字的形状、图中位置及采集条件会影响检测效果。混淆矩阵中主要的偏离项集中在背景列/行，数字类别之间的混淆不明显；后续统计也表明，在匹配成功的框里类别错误为 0。

独立速度测试使用 get_FPS.py，在 batch=1 条件下模型文件为 5.0 MB，单张推理延迟约 0.020 s，FPS 约为 49.3。该数值仅反映模型单张推理速度，不等同于完整图像读写、预处理和后处理的端到端吞吐。

### 4.4 边界框与中心坐标误差分析

为具体分析“预测框与人工标注框的差异”和“数字中心坐标的预测误差”，在 conf=0.25、NMS IoU=0.5 的检测设定下，对测试集全部 591 张图片、3546 个人工框进行统计。匹配规则是：在不考虑类别的情况下，按 IoU≥0.5 对人工框和预测框做一对一贪婪匹配；匹配后单独判断预测类别是否正确，并计算匹配框的 IoU 及中心坐标误差。中心误差按预测框中心与人工框中心的欧氏距离计算，并以图像对角线归一化。

| 统计项 | YOLOv5n 基线结果 |
| --- | --- |
| 人工框 / 预测框数量 | 3546 / 3546 |
| 位置匹配数（IoU≥0.5） | 3056（86.2%） |
| 匹配框中类别正确 / 类别错误 | 3056 / 0 |
| 漏检（未匹配 GT） / 未匹配预测 | 490 / 490 |
| 匹配框平均 IoU / 中位 IoU | 0.7593 / 0.7860 |
| 中心误差均值 / 中位数 | 1.43 px / 1.20 px |
| 中心误差 / 图像对角线（均值） | 0.188% |
| 中心误差 90% 分位（像素 / 对角线） | 2.77 px / 0.363% |

结果显示：匹配框的平均 IoU 为 0.759，中位 IoU 为 0.786；匹配框中心误差平均只有 1.43 像素，中位数 1.20 像素，约相当于图像对角线的 0.19%，90% 分位也只有 2.77 像素。也就是说，模型对目标中心的定位总体较准确，普通大小的数字在 640×320/640×480 的图像中误差很小；更重要的是边界框边缘、尺度和阈值匹配，导致 490 个（13.8%）人工框未达到 IoU≥0.5。按 3546 个框计算，匹配框类别错误为 0，说明本测试集上的误差主要不是“把数字认成另一个数字”，而是“框的位置或大小不够符合 IoU 阈值”。

这一区分很重要：mAP50 反映 IoU=0.5 下的检测能力，mAP50-95 对定位质量更敏感；Precision 和 Recall 又分别对应误检和漏检。不能只凭其中一个指标判断模型整体性能，也不能把定位不准简单等同于类别识别错误。

### 4.5 典型识别结果与错误案例

为展示作业要求的典型情况，从测试集中选取四幅代表图像，用绿色画出人工标注框、红色画出模型预测框，并放大目标区域；图中 GT 为人工框，P 为预测框，数字为预测置信度。四幅图对应正确、误检、漏检和定位不准确四类情况。

![典型识别结果：正确、误检、漏检与定位误差（GT 为绿框，预测为红框）](report-pics/failure_cases.jpg)

*图 20  典型识别结果：正确、误检、漏检与定位误差（GT 为绿框，预测为红框）*

| 类别 | 图片 | 目标与结果 |
| --- | --- | --- |
| 正确 | photo_20250718_003257_014.jpg | 6 个数字均匹配且类别正确，最小 IoU=0.871；图中数字 1 的中心误差约 1.0 px。 |
| 误检（未匹配预测） | photo_20250718_003805_026.jpg | 未匹配预测为数字 4，置信度 0.814；同图人工框数字 4 因 IoU<0.5 计为漏检。 |
| 漏检 | photo_20250718_003258_024.jpg | 人工框数字 1 在 IoU≥0.5 下未匹配；同图存在数字 1 的未匹配预测（置信度 0.763），但 IoU 不足。 |
| 定位不准确 | photo_20250718_003259_030.jpg | 匹配到的数字 1 框 IoU=0.541，中心误差 2.72 px；6 个框均匹配但整体 IoU 偏低。 |

在本测试集、conf=0.25 的设定下，模型对每张图都输出 6 个预测框，所有匹配框的类别均正确，未观察到数字之间的类别混淆。因此这里的“漏检”主要是定位偏差导致 IoU<0.5 的漏检，对应的“误检”是同一目标框未匹配到人工框后留下的未匹配预测；二者并不是“多出背景框”或“认错数字”。这一结果再次说明，本数据集的分类判别相对容易，主要瓶颈是边界框定位及训练/验证划分带来的评价偏差。

### 4.6 基线模型小结

YOLOv5n 在测试集上取得 Precision=0.8616、Recall=0.8618、F1=0.8617、mAP50=0.8331、mAP50-95=0.4348；mAP50 与 mAP50-95 的差距、以及 490 个 IoU<0.5 的人工框，都指向定位质量和严格 IoU 匹配的不足。匹配框类别错误为 0，说明数字类别识别本身不是主要错误来源。上述结论为下一节的模型改善尝试提供了依据：如果只追求类别识别，当前模型已较稳定；若希望改善 mAP50-95 或严格定位，则需要从模型结构、预训练、数据质量和训练/验证设置等方面入手。

## 5. 识别性能改善方法及实验结果

### 5.1 改善思路

结合前一节的误差分析，影响本任务识别效果的主要因素包括：训练集的标注质量（其中 3 处训练标签与测试标签不一致）、训练集与测试集重复、训练轮数和批大小、输入分辨率、数据增强、模型结构和预训练权重等。对于这个小规模、六类别、目标位置相对规则的数据集，数字类别本身较容易区分；更值得改善的是边界框定位、严格 IoU 下的表现以及数据划分的可靠性。

本次选择“改变模型结构并采用预训练权重”作为实际改善尝试：基线为 YOLOv5n 从头训练，改善尝试使用 YOLOv8n（预训练权重 yolov8n.pt）训练。同时，由于 num1to6dataset 仓库的原始脚本默认使用 CPU、100 epochs，且 batch=16，为了在本机 GPU 上完成可运行的课程实验，也调整了 device、epochs、workers 等项目。需要指出，这并非严格的单变量对照实验：模型结构、预训练权重、batch/workers 等多个条件同时变化，因此下一小节的对比只能作为工程尝试的结果分析，不能把全部差异因果归因于某一项。

改善尝试在项目二 num1to6dataset 中进行：使用与基线相同的数据集、相同的 labels/test 评价数据，使用 YOLOv8n 训练、测试并预测，结果保存在 runs/detect/num1to6/ 和 runs/detect/predict/；同时把训练脚本、结果、report-pics 和 README 更新提交到个人 fork 的 main 分支。

### 5.2 实施过程

首先，在 num1to6dataset 中检查数据配置并运行 validate_dataset.py：训练图片 4151 张、测试图片 591 张，训练/测试标签各 4151/591 个，全部 4742 个标签有效，标签问题和其他问题均为 0。验证脚本的终端输出如下：

![num1to6dataset 数据集验证输出](report-pics/dataset-validate.png)

*图 21  num1to6dataset 数据集验证输出*

为避免上游 main 中损坏的 labels/test 影响验证，训练前将个人 fork 的标签分支 2023116076（提交 94c960e）合并到了个人 fork 的 main。该操作只发生在个人 fork，上游 dusgroup 仓库和 PR #65 均未改动。

随后将 num1to6dataset 的 train.py、test.py、predict.py 适配到本机：train.py 使用 YOLOv8n 预训练权重，epochs 从 100 调整为 50、device 为 GPU 0、workers 为 4、batch=16；test.py 与 predict.py 使用 GPU 0，test.py 的验证输出显式指定 runs/detect/val。下列截图同时给出了当前 train.py 的模型与参数，以及通过 git show 看到的训练脚本改动记录：

![YOLOv8n 训练脚本配置与 git show 修改记录](report-pics/improvement-diff.png)

*图 22  YOLOv8n 训练脚本配置与 git show 修改记录*

训练使用 50 epochs、imgsz=640、batch=16、workers=4，训练耗时约 51.7 分钟；训练日志中若干 epoch 的损失如下：

| Epoch | train box | train cls | train dfl | val box | val cls | val dfl | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.82804 | 2.10222 | 1.1361 | 1.92736 | 1.00382 | 1.23583 | 0.74824 | 0.35395 |
| 5 | 1.58811 | 0.7079 | 1.0275 | 1.91385 | 0.77806 | 1.26099 | 0.80926 | 0.38816 |
| 20 | 1.53464 | 0.58374 | 1.009 | 1.91234 | 0.70934 | 1.26599 | 0.82828 | 0.42279 |
| 32 | 1.50502 | 0.55285 | 0.99956 | 1.89641 | 0.68825 | 1.32635 | 0.82418 | 0.44428 |
| 50 | 1.48979 | 0.49488 | 1.0263 | 1.87928 | 0.67161 | 1.30945 | 0.80228 | 0.44017 |

YOLOv8n 训练初期 train box/cls/dfl 约为 1.83/2.10/1.14，第 50 epoch 约为 1.49/0.49/1.03；val box/cls 损失从 1.93/1.00 降至 1.88/0.67，val dfl 略有上升（1.24→1.31）。训练损失下降，但 mAP50 在第 20 epoch 左右达到较高值后有所波动；按 fitness 选出的最佳轮次为第 32 epoch，该轮 mAP50=0.8242、mAP50-95=0.4443。与基线相比，预训练使 YOLOv8n 在第 1 epoch 就有 mAP50≈0.748，而从头训练的 YOLOv5n 第 1 epoch 为 0；这是预训练权重带来的收敛优势。

![YOLOv8n 训练过程（PowerShell 控制台）](report-pics/dataset-training-console.png)

*图 23  YOLOv8n 训练过程（PowerShell 控制台）*

![YOLOv8n 训练曲线 results.png](report-pics/dataset-training-results.png)

*图 24  YOLOv8n 训练曲线 results.png*

![YOLOv8n 混淆矩阵 confusion_matrix.png](report-pics/dataset-confusion-matrix.png)

*图 25  YOLOv8n 混淆矩阵 confusion_matrix.png*

![YOLOv8n 精确率-召回率曲线 PR_curve.png](report-pics/dataset-pr-curve.png)

*图 26  YOLOv8n 精确率-召回率曲线 PR_curve.png*

训练完成后运行 test.py 对 591 张测试图片进行评价，并用 predict.py 输出 591 张带检测框图像和 591 个 txt 预测标签。测试终端输出及预测示例如下：

![test.py 测试输出（含各类别指标）](report-pics/dataset-test-metrics.png)

*图 27  test.py 测试输出（含各类别指标）*

![YOLOv8n 预测结果示例 左](report-pics/dataset-predict-1.jpg)

![YOLOv8n 预测结果示例 右](report-pics/dataset-predict-2.jpg)

*图 28  YOLOv8n 预测结果示例*

### 5.3 改善前后的定量对比与分析

在同一批 591 张测试图片、同一套 labels/test 标注上，基线 YOLOv5n 与改善尝试 YOLOv8n 的结果对比如下。基线数值来自 val.py，改善模型数值来自 test.py；两者的评价数据相同，但训练配置并不完全相同，详见 5.4 节。

| 对比项 | YOLOv5n 基线 | YOLOv8n 改善尝试 |
| --- | --- | --- |
| 模型结构 / 预训练 | YOLOv5n / 从头训练 | YOLOv8n / yolov8n.pt 预训练 |
| 训练轮数 / batch | 50 / 32 | 50 / 16 |
| 训练耗时 | 约 42.2 分钟 | 约 51.7 分钟 |
| 参数量（训练阶段） | 2,509,634 | 3,012,018 |
| GFLOPs | 7.2 | 8.2 |
| 模型文件大小 | 5.0 MB | 约 6.0 MB |
| Precision | 0.8616 | 0.8410 |
| Recall | 0.8618 | 0.8412 |
| F1 | 0.8617 | 0.8411 |
| mAP50 | 0.8331 | 0.8087 |
| mAP50-95 | 0.4348 | 0.4453 |

从整体指标看，改善尝试并非全面提升：Precision、Recall 和 mAP50 分别下降约 0.0206、0.0206 和 0.0244，而 mAP50-95 上升约 0.0105；同时模型参数、GFLOPs、文件大小和训练时间均增加。也就是说，YOLOv8n 在更严格的 IoU 范围内略有优势，但在本数据、本训练设置下，宽松 IoU 的检测数量没有超过原始 YOLOv5n。按作业要求，改善不要求一定优于原始模型；这一“混合结果”本身也是可分析的结果。

各类别的 mAP50 和 mAP50-95 对比如下（YOLOv8n 数值来自 test.py 终端输出，保留三位小数）：

| 类别 | YOLOv5n mAP50 | YOLOv8n mAP50 | YOLOv5n mAP50-95 | YOLOv8n mAP50-95 | ΔmAP50-95 |
| --- | --- | --- | --- | --- | --- |
| huoxiang1 | 0.7655 | 0.743 | 0.3955 | 0.407 | +0.0115 |
| huoxiang2 | 0.8548 | 0.798 | 0.4505 | 0.433 | -0.0175 |
| huoxiang3 | 0.7980 | 0.797 | 0.4198 | 0.448 | +0.0282 |
| huoxiang4 | 0.8580 | 0.857 | 0.4477 | 0.466 | +0.0183 |
| huoxiang5 | 0.8681 | 0.847 | 0.4424 | 0.468 | +0.0256 |
| huoxiang6 | 0.8543 | 0.811 | 0.4530 | 0.449 | -0.0040 |

![基线 YOLOv5n 与改善尝试 YOLOv8n 的测试集指标对比](report-pics/improvement_comparison.png)

*图 29  基线 YOLOv5n 与改善尝试 YOLOv8n 的测试集指标对比*

进一步在相同的 conf=0.25 与位置匹配 IoU≥0.5 设定下比较两者的匹配和定位情况，结果如下：

| 匹配统计 | YOLOv5n | YOLOv8n |
| --- | --- | --- |
| 人工框数 | 3546 | 3546 |
| 预测框数 | 3546 | 3546 |
| 位置匹配数 | 3056（86.2%） | 2982（84.1%） |
| 匹配框类别正确数 | 3056 | 2982 |
| 匹配框类别错误数 | 0 | 0 |
| 漏检（IoU<0.5） | 490 | 564 |
| 未匹配预测 | 490 | 564 |
| 平均 IoU | 0.7593 | 0.7659 |
| 中心误差均值 / 中位数 | 1.43 px / 1.20 px | 1.42 px / 1.17 px |
| 中心误差均值（对角线百分比） | 0.188% | 0.186% |

![匹配框的中心误差与 IoU 分布对比（conf=0.25，IoU≥0.5 匹配）](report-pics/center_error_iou.png)

*图 30  匹配框的中心误差与 IoU 分布对比（conf=0.25，IoU≥0.5 匹配）*

对比可见：YOLOv8n 的位置匹配数为 2982（84.1%），低于 YOLOv5n 的 3056（86.2%）；匹配框平均 IoU 略高（0.766 对 0.759），中心误差均值几乎相同（1.42 对 1.43 像素）。这解释了整体指标的混合结果：YOLOv8n 在已匹配框上的 IoU 略高，但未匹配框更多，因此在 IoU=0.5 的 mAP50 和 Recall 上没有优势；mAP50-95 对严格 IoU 更敏感，因此略有上升。中心误差本身很小、两者近似，说明差异更多来自边界框尺寸/边缘与匹配阈值，而非目标中心定位。

按类别看，YOLOv8n 的改善主要集中在 huoxiang3、huoxiang4、huoxiang5（mAP50-95 分别提高 0.0282、0.0183、0.0256），而 huoxiang2 和 huoxiang6 分别下降 0.0175 和 0.0040；huoxiang1 仍然是两类模型中最低的类别。也就是说，改善效果具有明显的类别差异，不能简单地说“新模型整体更好”。

### 5.4 实验局限与原因分析

本次改善尝试存在三方面局限，必须如实说明。第一，原有训练脚本和本报告沿用了仓库 data.yaml 中 val: images/test 的设置；这意味着每轮训练的模型选择和最终测试使用同一批测试图像。第二，测试集 591 张图片全部与训练集图片重复，训练集还包含图像中可能存在同类目标。这会使验证/测试指标偏乐观，并使改善前后的对比不再是无偏的泛化性能比较。第三，本次将模型结构、预训练权重、batch/workers 等同时改变，且受课程时间限制只训练 50 epochs，不能把差异严格归因于单一因素。

因此，本节的结论应理解为“在现有数据和训练配置下的工程尝试”：改变为预训练 YOLOv8n 没有带来 mAP50 和 P/R 的全面提升，只在 mAP50-95 上略有改善；这不能证明 YOLOv8n 在本任务上一定优于 YOLOv5n。要得到严格的改善结论，应首先去重并重新划分训练/验证/测试集，确保最终测试数据不参与训练和模型选择，再在相同训练轮数、batch、增强和模型规模条件下进行比较。这一点也是本次实践最需要改进的地方。

此外，数据集中仍存在 3 处训练集标签类别错误；测试集 4742 个标签的形式校验全部通过，但形式正确并不代表语义和划分完全无误。后续如果继续实验，应先清洗训练标签、去除 train/test 重复，再讨论模型结构和超参数的改善效果。

## 6. 总结与体会

本次实践围绕数字 1–6 的目标检测，完成了数据标注核验、Git/GitHub 协作、YOLOv5n 训练与评价、YOLOv8n 改善尝试以及结果分析。通过实践，我对“从数据到模型、再到评价和改善”的完整流程有了更具体的理解：数据标注的格式和一致性决定了后续训练与评价的可信度；Git 的分支、提交、推送和 Pull Request 则让修改过程可以追溯；模型指标需要结合混淆矩阵、类别表现、IoU、中心误差和实际图片共同解释，不能只看一个 mAP 或准确率。

本次的主要量化结论是：基线 YOLOv5n 的 Precision/Recall/F1 约为 0.8616/0.8618/0.8617，mAP50=0.8331、mAP50-95=0.4348；在 conf=0.25、IoU≥0.5 的位置匹配中，匹配框类别错误为 0，490 个人工框因 IoU 不足计为漏检，平均中心误差约 1.43 像素。改善尝试 YOLOv8n 取得 Precision/Recall=0.8410/0.8412、mAP50=0.8087、mAP50-95=0.4453：它在严格 IoU 上略有优势，但 mAP50 和 P/R 没有提高，且模型更大、训练时间更长，因此改善效果属于“部分有效、总体混合”。

本次实践也让我认识到数据质量和方法学的重要性。测试集与训练集重复、训练验证使用同一批 images/test、训练集仍有少量标签错误，这些问题都会使指标偏乐观，并削弱改善对比的可信度。受既有实验设置和时间限制，本次报告没有重新划分验证集并重训，但已在报告中明确说明；今后应先去重并清洗数据，再严格划分训练/验证/测试集，在同一套无偏条件下比较不同模型、预训练权重、训练轮次、输入分辨率和数据增强策略。

此外，本次通过 Git 命令、分支管理和 Pull Request 学习了团队协作与版本管理，也体会到报告中保留原始过程截图、记录真实命令和实际指标的重要性。后续还可以尝试 YOLOv8s/m、YOLOv5s/m、数据增强、学习率与 batch 调整、close_mosaic、ONNX/TensorRT 部署等方向，并在更规范的实验条件下验证其效果。

---

## 附录：链接与文件

- 两个个人 GitHub 仓库：digitRecognition（https://github.com/z318-l/digitRecognition）、num1to6dataset（https://github.com/z318-l/num1to6dataset）
- 数据集标签 PR：https://github.com/dusgroup/num1to6dataset/pull/65
- 报告文件：digitRecognition/report.md；图片目录：digitRecognition/report-pics/
- 基线运行目录：digitRecognition/runs/train/YOLOv5/、runs/test/yolov5s/、runs/detect/detect/
- 改善运行目录：num1to6dataset/runs/detect/num1to6/、runs/detect/val/、runs/detect/predict/
- 主要提交：digitRecognition 的 3320e20、b3096ec、962ddad；num1to6dataset 的 94c960e、8b0d64c、04ba0fa
- 说明：原报告中的过程图片均保留在本报告和 report-pics/ 中，并新增了定位误差分析、典型错误案例和 Git 命令截图。

