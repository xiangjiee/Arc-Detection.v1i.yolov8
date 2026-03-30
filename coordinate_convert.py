import numpy as np
import pyrealsense2 as rs

# ==============================
# 自动读取 RealSense 内参
# ==============================

def get_camera_intrinsics():

    pipeline = rs.pipeline()
    config = rs.config()

    config.enable_stream(
        rs.stream.color,
        640,
        480,
        rs.format.bgr8,
        30
    )

    profile = pipeline.start(config)

    color_stream = profile.get_stream(
        rs.stream.color
    )

    intr = color_stream \
        .as_video_stream_profile() \
        .get_intrinsics()

    pipeline.stop()

    return intr


# ==============================
# 获取真实内参
# ==============================

intr = get_camera_intrinsics()

fx = intr.fx
fy = intr.fy

cx0 = intr.ppx
cy0 = intr.ppy

print("\n====== 相机内参 ======")
print("fx =", fx)
print("fy =", fy)
print("cx =", cx0)
print("cy =", cy0)



def pixel_to_camera(cx, cy, depth):
    """
    像素坐标 → 相机坐标

    输入：
        cx, cy : 像素坐标
        depth  : 深度（米）

    输出：
        X, Y, Z : 相机坐标（米）
    """

    if depth is None:
        return None

    # ==============================
    # 像素 → 相机坐标
    # ==============================

    X = (cx - cx0) * depth / fx
    Y = (cy - cy0) * depth / fy
    Z = depth

    print(
        f"相机坐标: "
        f"X={X:.3f} m "
        f"Y={Y:.3f} m "
        f"Z={Z:.3f} m"
    )

    return X, Y, Z