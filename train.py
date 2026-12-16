import warnings, os
# os.environ["CUDA_VISIBLE_DEVICES"]="-1"                 # 代表用cpu训练 不推荐！没意义！ 而且有些模块不能在cpu上跑
# os.environ["CUDA_VISIBLE_DEVICES"]="0"                  # 代表用第一张卡进行训练  0：第一张卡 1：第二张卡
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('ultralytics/cfg/models/v5/yolov5.yaml')
    # model.load(' ') # loading pretrain weights
    model.train(data='data.yaml',                      # 数据集配置文件：里面定义了 train/val 路径和类别 names
                cache=False,                              # 是否缓存数据： True：首次加载后放内存，加速训练但占用内存大 ; False：每个 epoch 都从硬盘重新读
                imgsz=640,                                # 训练时输入图片的尺寸（长宽），越大越精细，但显存压力越大
                epochs=50,                                # 训练轮数（原 100，为控制训练时间调整为 50）
                batch=32,                                 # 每次迭代喂给网络的图片数量
                close_mosaic=0,                           # 在最后 N 个 epoch 关闭 mosaic 增强；close_mosaic=0表示一直使用mosaic
                workers=8,                                # DataLoader 线程数，负责读图 & 增强
                optimizer='SGD',                          # 优化器 SGD
                # device='0,1',                           # 指定显卡和多卡训练
                # resume=True,                            # 断点续训： True表示自动从上一次的 last.pt 接着训练
                # amp=False,                              # 混合精度训练：True（默认）表示用 FP16，加速训练并省显存
                project='runs/train',                     # 结果保存的根目录
                name='YOLOv5',                            # 本次实验的子目录名
                )
