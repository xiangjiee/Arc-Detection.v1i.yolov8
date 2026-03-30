import cv2
from ultralytics import YOLO

import pyrealsense2 as rs
import numpy as np

from depth_test import get_depth
from coordinate_convert import pixel_to_camera
from robot_control import move_robot_to_target

# 加载模型
model = YOLO("runs/detect/train/weights/best.pt")

class_names = model.names

# ===============================
# RealSense 初始化
# ===============================

pipeline = rs.pipeline()  # 创建一个相机数据管道
config = rs.config()  # 创建相机配置对象

## 打开RGB图像流
config.enable_stream(
    rs.stream.color,  # 打开彩色图像（RGB）
    640,
    480,
    rs.format.bgr8,  #图像格式：BGR
    30
)

config.enable_stream(
    rs.stream.depth,  # 打开深度数据，每个像素=距离
    640,
    480,
    rs.format.z16,  # 16位深度格式
    30
)

pipeline.start(config)  # 启动相机

## 获取真实相机内参
profile = pipeline.get_active_profile()

color_profile = profile.get_stream(
    rs.stream.color
)

intr = color_profile \
    .as_video_stream_profile() \
    .get_intrinsics()

print("\n====== 相机真实内参 ======")

print("fx =", intr.fx)
print("fy =", intr.fy)
print("cx =", intr.ppx)
print("cy =", intr.ppy)


# 深度对齐到RGB
align = rs.align(rs.stream.color)


selected_box = None
selected_class = None

paused = False
printed = False

zoom_factor = 1.0
zooming = True


def mouse_callback(event, x, y, flags, param):

    global selected_box, selected_class
    global paused, printed, zoom_factor, zooming

    if event == cv2.EVENT_LBUTTONDOWN:

        boxes = param["boxes"]
        classes = param["classes"]

        for box, cls in zip(boxes, classes):

            x1, y1, x2, y2 = box

            if x1 < x < x2 and y1 < y < y2:

                selected_box = box
                selected_class = cls

                paused = True
                printed = False

                zoom_factor = 1.0
                zooming = True

                print("已选择目标")


cv2.namedWindow("YOLO Detection")

current_boxes = []
current_classes = []

while True:

    if not paused:
        # ===============================
        # 获取 RealSense 帧
        # ===============================
        frames = pipeline.wait_for_frames()

        aligned_frames = align.process(frames)

        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()

        if not color_frame:
            continue

        frame = np.asanyarray(
            color_frame.get_data()
        )

        depth_image = np.asanyarray(
            depth_frame.get_data()
        )

        depth_colormap = cv2.applyColorMap(
            cv2.convertScaleAbs(
                depth_image,
                alpha=0.03
            ),
            cv2.COLORMAP_JET
        )

        results = model(frame)

        current_boxes = []
        current_classes = []

        for r in results:

            boxes = r.boxes.xyxy
            classes = r.boxes.cls

            for box, cls in zip(boxes, classes):

                x1, y1, x2, y2 = map(int, box)

                current_boxes.append([x1, y1, x2, y2])
                current_classes.append(int(cls))

    frame_h, frame_w = frame.shape[:2]

    display_frame = frame.copy()

    if selected_box is not None:

        x1, y1, x2, y2 = selected_box

        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        class_name = class_names[selected_class]

        # ===== 输出一次 =====

        if not printed:
            print("目标类别:", class_name)
            print("中心坐标(cx, cy):", cx, cy)

            # ===== 获取深度 =====

            depth = get_depth(
                depth_frame,
                cx,
                cy
            )

            print("目标深度:", depth, "m")

            # ===== 坐标转换 =====

            camera_xyz = pixel_to_camera(
                cx,
                cy,
                depth
            )

            # ===== 控制机械臂 =====
            print("目标三维坐标:", camera_xyz)
            if camera_xyz is not None:
                X, Y, Z = camera_xyz

                move_robot_to_target(
                    X,
                    Y,
                    Z
                )

            printed = True

        # ===== 放大 =====

        if zooming:

            zoom_factor *= 1.05

        roi_w = int(frame_w / zoom_factor)
        roi_h = int(frame_h / zoom_factor)

        rx1 = max(0, cx - roi_w // 2)
        ry1 = max(0, cy - roi_h // 2)

        rx2 = min(frame_w, cx + roi_w // 2)
        ry2 = min(frame_h, cy + roi_h // 2)

        roi = frame[ry1:ry2, rx1:rx2]

        if roi.size > 0:

            display_frame = cv2.resize(
                roi,
                (frame_w, frame_h)
            )

        # ===== 计算框在新画面的位置 =====

        scale_x = frame_w / (rx2 - rx1)
        scale_y = frame_h / (ry2 - ry1)

        new_x1 = int((x1 - rx1) * scale_x)
        new_y1 = int((y1 - ry1) * scale_y)

        new_x2 = int((x2 - rx1) * scale_x)
        new_y2 = int((y2 - ry1) * scale_y)

        # ===== 画红框（关键）=====

        cv2.rectangle(
            display_frame,
            (new_x1, new_y1),
            (new_x2, new_y2),
            (0,0,255),
            3
        )

        # ===== 画中心点 =====

        center_x = int((new_x1 + new_x2) / 2)
        center_y = int((new_y1 + new_y2) / 2)

        cv2.circle(
            display_frame,
            (center_x, center_y),
            6,
            (255,0,0),
            -1
        )

        # ===== 判断是否只剩目标 =====

        other_targets = 0

        for box in current_boxes:

            if box != selected_box:

                bx1, by1, bx2, by2 = box

                if (bx1 >= rx1 and by1 >= ry1 and
                    bx2 <= rx2 and by2 <= ry2):

                    other_targets += 1

        if other_targets == 0:

            zooming = False

        # ===== 显示类别 =====

        cv2.putText(
            display_frame,
            f"Class: {class_name}",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,0),
            2
        )

        # ===== 状态 =====

        status = "Zooming" if zooming else "Target Locked"

        cv2.putText(
            display_frame,
            status,
            (30, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,255),
            2
        )

    else:

        for box, cls in zip(current_boxes, current_classes):

            x1, y1, x2, y2 = box

            class_name = class_names[cls]

            cv2.rectangle(
                display_frame,
                (x1, y1),
                (x2, y2),
                (0,255,0),
                2
            )

            cv2.putText(
                display_frame,
                class_name,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0,255,0),
                2
            )

    cv2.setMouseCallback(
        "YOLO Detection",
        mouse_callback,
        {
            "boxes": current_boxes,
            "classes": current_classes
        }
    )

    cv2.imshow("YOLO Detection", display_frame)

    key = cv2.waitKey(30)

    if key == 27:
        break

    if key == ord('r'):

        paused = False
        selected_box = None
        selected_class = None

        printed = False

        zoom_factor = 1.0
        zooming = True

pipeline.stop()
cv2.destroyAllWindows()
cv2.imshow("Depth", depth_colormap)