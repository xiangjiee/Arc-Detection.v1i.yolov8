from ultralytics import YOLO
import cv2

class YOLODetector:

    def __init__(self, model_path):

        # 加载模型
        self.model = YOLO(model_path)

    def detect(self, frame):

        # 推理
        results = self.model(frame)

        # 画框
        annotated_frame = results[0].plot()

        return annotated_frame, results