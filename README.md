如何使用深度学习目标检测算法yolov8训练无人机红外可见光行人目标检测数据集 识别红外可见光行人检测
@[toc]

无人机红外可见光行人目标检测数据集，15400张
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/bfa57e1da3d34d5c82617ebefbaf29bf.png)

数据集1类，person，jpg图片及相 对应 标签xml格式
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/61192732029d4c1abb831b506a01aae5.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6aecd3adcb1a4ecebd1edfd92e025fe5.png)
从安装依赖到构建 GUI 应用程序的详细步骤和代码。

---

### **1. 安装依赖**

确保安装了必要的库：

```bash
pip install ultralytics opencv-python pyqt5 pandas lxml torch torchvision
```

---

### **2. 数据准备**

#### **2.1 数据集结构**
假设数据集目录结构如下：
```
dataset/
├── images/
│   ├── train/
│   │   ├── img1.jpg
│   │   ├── img2.jpg
│   │   └── ...
│   └── val/
│       ├── img1.jpg
│       ├── img2.jpg
│       └── ...
├── labels/
│   ├── train/
│   │   ├── img1.xml
│   │   ├── img2.xml
│   │   └── ...
│   └── val/
│       ├── img1.xml
│       ├── img2.xml
│       └── ...
```

#### **2.2 标签格式**
XML 文件示例：
```xml
<annotation>
    <filename>img1.jpg</filename>
    <size>
        <width>640</width>
        <height>480</height>
    </size>
    <object>
        <name>person</name>
        <bndbox>
            <xmin>100</xmin>
            <ymin>150</ymin>
            <xmax>200</xmax>
            <ymax>300</ymax>
        </bndbox>
    </object>
</annotation>
```

#### **2.3 数据集预处理**
将 XML 标签转换为 YOLOv8 所需的 COCO 格式（txt 文件）。

```python
import os
import xml.etree.ElementTree as ET

def convert_xml_to_yolo(xml_file, output_dir):
    tree = ET.parse(xml_file)
    root = tree.getroot()

    size = root.find('size')
    width = int(size.find('width').text)
    height = int(size.find('height').text)

    with open(os.path.join(output_dir, os.path.splitext(os.path.basename(xml_file))[0] + ".txt"), "w") as f:
        for obj in root.findall('object'):
            name = obj.find('name').text
            if name != 'person':
                continue

            bbox = obj.find('bndbox')
            xmin = float(bbox.find('xmin').text)
            ymin = float(bbox.find('ymin').text)
            xmax = float(bbox.find('xmax').text)
            ymax = float(bbox.find('ymax').text)

            # 转换为 YOLO 格式
            x_center = (xmin + xmax) / 2 / width
            y_center = (ymin + ymax) / 2 / height
            bbox_width = (xmax - xmin) / width
            bbox_height = (ymax - ymin) / height

            f.write(f"0 {x_center} {y_center} {bbox_width} {bbox_height}\n")

# 遍历所有 XML 文件并转换
for split in ['train', 'val']:
    xml_dir = f"dataset/labels/{split}"
    output_dir = f"dataset/labels_yolo/{split}"
    os.makedirs(output_dir, exist_ok=True)
    for xml_file in os.listdir(xml_dir):
        convert_xml_to_yolo(os.path.join(xml_dir, xml_file), output_dir)
```

---

### **3. 配置 YOLOv8**

创建一个 YAML 文件（如 `data.yaml`），用于定义数据集路径和类别名称：

```yaml
train: ./dataset/images/train
val: ./dataset/images/val

nc: 1  # 类别数量
names: ['person']  # 类别名称
```

---

### **4. 训练与评估**

#### **4.1 训练代码**

```python
from ultralytics import YOLO

def train_model():
    # 加载预训练模型
    model = YOLO('yolov8n.pt')  # 使用 YOLOv8 Nano 预训练模型

    # 开始训练
    model.train(
        data='data.yaml',       # 数据集配置文件
        epochs=50,              # 训练轮数
        imgsz=640,              # 输入图片尺寸
        batch=16,               # 批次大小
        device='cuda',          # 使用 GPU
        workers=8,              # 数据加载线程数
        project='runs/train',   # 训练结果保存路径
        name='exp'              # 实验名称
    )

if __name__ == "__main__":
    train_model()
```

#### **4.2 评估代码**

```python
from ultralytics import YOLO

def evaluate_model():
    model = YOLO("runs/train/exp/weights/best.pt")
    metrics = model.val()  # 在验证集上评估模型
    print(metrics)

if __name__ == "__main__":
    evaluate_model()
```

---

### **5. 构建 GUI 应用程序**

完整 PyQt5 界面代码如下：

```python
from PyQt5.QtWidgets import QApplication, QMainWindow, QPushButton, QLabel, QVBoxLayout, QWidget, QFileDialog, QMessageBox
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer
from ultralytics import YOLO
import cv2
import pandas as pd
import os

class PedestrianDetector(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("行人检测系统")
        self.setGeometry(100, 100, 800, 600)

        # 初始化模型
        self.model = YOLO("runs/train/exp/weights/best.pt")  # 加载训练好的模型

        # UI 元素
        self.label = QLabel(self)
        self.label.setGeometry(50, 50, 700, 400)

        self.btn_image = QPushButton("选择图片", self)
        self.btn_video = QPushButton("选择视频", self)
        self.btn_camera = QPushButton("打开摄像头", self)
        self.btn_export = QPushButton("导出结果", self)

        self.btn_image.setGeometry(50, 500, 150, 40)
        self.btn_video.setGeometry(220, 500, 150, 40)
        self.btn_camera.setGeometry(390, 500, 150, 40)
        self.btn_export.setGeometry(560, 500, 150, 40)

        # 绑定按钮事件
        self.btn_image.clicked.connect(self.detect_single_image)
        self.btn_video.clicked.connect(self.detect_video)
        self.btn_camera.clicked.connect(self.open_camera)
        self.btn_export.clicked.connect(self.export_results)

        # 视频捕获相关
        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

        # 存储检测结果
        self.results_data = []

    def detect_single_image(self):
        """检测单张图片"""
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.jpg *.png)")
        if file_path:
            self.process_image(file_path)

    def detect_video(self):
        """检测视频文件"""
        file_path, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "Videos (*.mp4 *.avi)")
        if file_path:
            self.cap = cv2.VideoCapture(file_path)
            self.timer.start(30)

    def open_camera(self):
        """打开摄像头进行实时检测"""
        self.cap = cv2.VideoCapture(0)
        self.timer.start(30)

    def update_frame(self):
        """更新视频帧或摄像头捕获的画面"""
        ret, frame = self.cap.read()
        if ret:
            self.process_image(frame=frame, is_video=True)

    def process_image(self, file_path=None, frame=None, is_video=False):
        """处理图片并显示结果"""
        if not is_video:
            frame = cv2.imread(file_path)

        # 使用 YOLOv8 进行检测
        results = self.model(frame)

        # 统计目标数量
        counts = {'person': 0}
        for result in results:
            boxes = result.boxes.xyxy.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()

            for box, cls, conf in zip(boxes, classes, confidences):
                class_name = self.model.names[int(cls)]
                counts[class_name] += 1

                x1, y1, x2, y2 = map(int, box)
                label = f"{class_name} {conf:.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            # 保存检测结果
            if not is_video:
                self.results_data.append({
                    "file": file_path,
                    **counts,
                    "detection_time": pd.Timestamp.now()
                })

        # 显示结果
        if is_video:
            self.display_frame(frame)
        else:
            self.display_image(frame)

    def display_image(self, frame):
        """显示图片"""
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channel = frame.shape
        bytes_per_line = 3 * width
        q_img = QImage(frame.data, width, height, bytes_per_line, QImage.Format_RGB888)
        self.label.setPixmap(QPixmap.fromImage(q_img))

    def display_frame(self, frame):
        """显示视频帧"""
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channel = frame.shape
        bytes_per_line = 3 * width
        q_img = QImage(frame.data, width, height, bytes_per_line, QImage.Format_RGB888)
        self.label.setPixmap(QPixmap.fromImage(q_img))

    def export_results(self):
        """导出检测结果为 Excel 或 CSV 文件"""
        if not self.results_data:
            QMessageBox.warning(self, "警告", "没有检测结果可导出！")
            return

        file_path, _ = QFileDialog.getSaveFileName(self, "保存结果", "", "Excel Files (*.xlsx);;CSV Files (*.csv)")
        if file_path:
            df = pd.DataFrame(self.results_data)
            if file_path.endswith(".xlsx"):
                df.to_excel(file_path, index=False)
            elif file_path.endswith(".csv"):
                df.to_csv(file_path, index=False)
            QMessageBox.information(self, "成功", "结果已导出！")

if __name__ == "__main__":
    app = QApplication([])
    window = PedestrianDetector()
    window.show()
    app.exec_()
```

---

### **6. 功能总结**

1. **数据预处理**：将 XML 标签转换为 YOLO 格式。
2. **训练与评估**：使用 YOLOv8 训练模型并评估性能。
3. **GUI 应用程序**：支持图片、视频和摄像头检测，并导出结果。
4. **推理**：实时检测行人目标。\
