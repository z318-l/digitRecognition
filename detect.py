import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO


if __name__ == '__main__':
    model = YOLO('runs/train/YOLOv5/weights/best.pt')           # 训练得出的权重文件路径
    model.predict(source='../num1to6dataset/images/test',       # 推理检测数据集路径
                  imgsz=640,                                    # 推理时的输入尺寸，需与训练时大致一致
                  project='runs/detect',                        # 推理结果保存的根目录
                  name='detect',                                # 本次推理的子目录名
                  save=True,                                    # 是否保存带检测框的结果图片/视频
                  # conf=0.2,                                   # 置信度阈值（confidence threshold），模型只保留置信度 >= 该值的目标
                  # iou=0.7,                                    # NMS 的 IoU 阈值，用于去除重叠框
                  # agnostic_nms=True,                          # 类别无关的 NMS： True：不同类别之间也会互相抑制；False：每个类别单独做 NMS
                  # visualize=True,                             # 可视化特征图（feature maps）
                  # line_width=2,                               # 绘制检测框的线宽（像素），默认自适应图片大小
                  # show_conf=False,                            # 是否在图片上显示置信度数字：
                  # show_labels=False,                          # 是否显示类别标签文字
                  # save_txt=True,                              # 是否保存 txt 结果（YOLO 格式的标签文件）
                  # save_crop=True,                             # 是否保存检测到的目标裁剪图
                )
