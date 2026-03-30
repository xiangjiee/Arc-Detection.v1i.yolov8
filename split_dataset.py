import os
import random
import shutil

# ==========================
# 参数设置
# ==========================

image_dir = "./ex/train"             # PNG图片目录
label_dir = "./ex/train_labels"      # TXT标签目录

output_dir = "dataset"          # 输出目录

train_ratio = 0.7
val_ratio = 0.1
test_ratio = 0.2

random.seed(42)

# ==========================
# 获取所有图片
# ==========================

images = [
    f for f in os.listdir(image_dir)
    if f.endswith(".png")
]

if len(images) == 0:
    print("错误：没有找到PNG图片！")
    exit()

print("找到图片数量:", len(images))

# 打乱顺序
random.shuffle(images)

# ==========================
# 计算划分
# ==========================

total = len(images)

train_end = int(total * train_ratio)
val_end = train_end + int(total * val_ratio)

train_files = images[:train_end]
val_files = images[train_end:val_end]
test_files = images[val_end:]

print("Train:", len(train_files))
print("Valid:", len(val_files))
print("Test:", len(test_files))

# ==========================
# 创建目录
# ==========================

for split in ["train", "valid", "test"]:

    os.makedirs(
        os.path.join(output_dir, "images", split),
        exist_ok=True
    )

    os.makedirs(
        os.path.join(output_dir, "labels", split),
        exist_ok=True
    )

# ==========================
# 复制函数
# ==========================

missing_labels = []

def copy_files(file_list, split):

    for img_file in file_list:

        name = os.path.splitext(img_file)[0]

        label_file = name + ".txt"

        src_img = os.path.join(image_dir, img_file)
        src_label = os.path.join(label_dir, label_file)

        dst_img = os.path.join(
            output_dir,
            "images",
            split,
            img_file
        )

        dst_label = os.path.join(
            output_dir,
            "labels",
            split,
            label_file
        )

        # 复制图片
        shutil.copy(src_img, dst_img)

        # 检查标签
        if os.path.exists(src_label):

            shutil.copy(src_label, dst_label)

        else:

            missing_labels.append(label_file)

# ==========================
# 执行复制
# ==========================

copy_files(train_files, "train")
copy_files(val_files, "valid")
copy_files(test_files, "test")

# ==========================
# 结果提示
# ==========================

if len(missing_labels) > 0:

    print("\n警告：以下标签缺失：")

    for m in missing_labels[:10]:
        print(m)

    print("缺失标签总数:", len(missing_labels))

else:

    print("\n所有标签匹配成功！")

print("\n数据集划分完成！")