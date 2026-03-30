import numpy as np
import requests
import math

# ==============================
# Z1 控制地址
# ==============================

ROBOT_URL = "http://192.168.123.164:8000/unitree/z1"


# ==============================
# 目标安全距离（夹爪前方）
# ==============================

SAFE_DISTANCE = 0.3   # 30cm


# ==============================
# 相机 → 末端 外参（初始估计）
# 必须后期标定
# ==============================

Tec = np.array([
    [1, 0, 0, -0.05],   # 后5cm
    [0, 1, 0,  0.00],   # 左右居中
    [0, 0, 1, -0.08],   # 下8cm
    [0, 0, 0,  1]
])


# ==============================
# 相机坐标 → 机械臂坐标
# ==============================

def camera_to_robot(X, Y, Z):

    Pc = np.array([X, Y, Z, 1])

    Pr = Tec @ Pc

    return Pr[0], Pr[1], Pr[2]


# ==============================
# 计算机械臂目标位置
# ==============================

def compute_target_position(X, Y, Z):

    robot_X, robot_Y, robot_Z = camera_to_robot(
        X,
        Y,
        Z
    )

    # 向前留安全距离

    target_X = robot_X
    target_Y = robot_Y
    target_Z = robot_Z - SAFE_DISTANCE

    print("\n====== 机械臂目标位置 ======")

    print(
        f"目标位置: "
        f"X={target_X:.3f} "
        f"Y={target_Y:.3f} "
        f"Z={target_Z:.3f}"
    )

    return target_X, target_Y, target_Z


# ==============================
# 计算夹爪朝向（关键）
# ==============================

def compute_orientation(X, Y):

    # 朝向目标

    yaw = math.atan2(Y, X)

    roll = 0
    pitch = 1.57

    print(
        f"姿态: "
        f"roll={roll:.2f} "
        f"pitch={pitch:.2f} "
        f"yaw={yaw:.2f}"
    )

    return roll, pitch, yaw


# ==============================
# 发送 MoveJ 指令
# ==============================

def send_move_command(
        X,
        Y,
        Z,
        roll,
        pitch,
        yaw):

    data = {
        "func": "MoveJ",
        "args": {

            "posture": [
                X,
                Y,
                Z,
                roll,
                pitch,
                yaw
            ],

            "maxSpeed": 0.3
        }
    }

    try:

        r = requests.post(
            ROBOT_URL,
            json=data,
            timeout=3
        )

        print("机械臂响应:", r.text)

    except Exception as e:

        print("机械臂通信失败:", e)


# ==============================
# 主控制函数（最终执行）
# ==============================

def move_robot_to_target(X, Y, Z):

    print("\n====== 开始控制机械臂 ======")

    # 计算目标位置

    target_X, target_Y, target_Z = compute_target_position(
        X,
        Y,
        Z
    )

    # 计算姿态

    roll, pitch, yaw = compute_orientation(
        target_X,
        target_Y
    )

    # 发送运动指令

    send_move_command(
        target_X,
        target_Y,
        target_Z,
        roll,
        pitch,
        yaw
    )