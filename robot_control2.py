import numpy as np
import requests

# ==============================
# 机械臂参数
# ==============================

# 目标前方距离（单位：米）
SAFE_DISTANCE = 0.5

# ==============================
# 末端 → 相机 外参（手眼标定）
# ==============================
# 先用测量值（不是最终值）

Tec = np.array([
    [1, 0, 0, 0.05],   # 相机在末端前5cm
    [0, 1, 0, 0.00],
    [0, 0, 1, 0.10],   # 上10cm
    [0, 0, 0, 1]
])


# ==============================
# 相机 → 机械臂 坐标转换
# ==============================

def camera_to_robot(X, Y, Z):
    """
    相机坐标 → 机械臂坐标

    现在假设：
    相机安装在末端
    相机坐标 ≈ 机械臂末端坐标

    后面会加入：
    外参矩阵（真正精确）
    """

    # 当前先直接返回
    return X, Y, Z


# ==============================
# 计算机械臂目标位置
# ==============================

def compute_target_position(X, Y, Z):
    """
    计算机械臂应该移动到的位置

    目标前方 0.5m
    """

    robot_X, robot_Y, robot_Z = camera_to_robot(
        X,
        Y,
        Z
    )

    # 向前移动到目标前方0.5m

    target_X = robot_X
    target_Y = robot_Y
    target_Z = robot_Z - SAFE_DISTANCE

    print("\n====== 机械臂目标位置 ======")

    print(
        f"目标位置: "
        f"X={target_X:.3f} m "
        f"Y={target_Y:.3f} m "
        f"Z={target_Z:.3f} m"
    )

    return target_X, target_Y, target_Z


# ==============================
# 模拟机械臂移动
# ==============================

def move_robot_to_target(X, Y, Z):
    """
    模拟机械臂移动

    后面替换成：
    Unitree Z1 API
    """

    target_X, target_Y, target_Z = compute_target_position(
        X,
        Y,
        Z
    )

    print("\n====== 模拟机械臂运动 ======")

    print(
        f"机械臂移动到: "
        f"X={target_X:.3f}, "
        f"Y={target_Y:.3f}, "
        f"Z={target_Z:.3f}"
    )

    print("机械臂已到达目标前方 0.5m")

    return target_X, target_Y, target_Z