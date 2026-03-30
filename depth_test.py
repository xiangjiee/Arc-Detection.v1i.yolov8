## 接入真实 D400 相机使用
def get_depth(depth_frame, x, y):

    depth = depth_frame.get_distance(
        int(x),
        int(y)
    )

    print(
        f"深度 at ({x},{y}) = {depth:.3f} m"
    )

    return depth






# ## 模拟相机的使用
# def get_depth(cx, cy):
#
#     """
#     根据像素坐标获取深度
#     现在先模拟
#     """
#
#     # ===== 模拟深度 =====
#
#     depth = 1.2   # 单位：米
#
#     print(
#         f"模拟深度 at ({cx},{cy}) = {depth} m"
#     )
#
#     return depth

