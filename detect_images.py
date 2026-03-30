"""
电表设备检测程序
使用训练好的 yolov8n-meter 模型检测图片中的电力设备
自动保存检测结果图片和详细记录
"""

from ultralytics import YOLO
import os
from datetime import datetime
import json

# 配置路径
BASE_DIR = r"D:\shixi\yolo\Arc Detection.v1i.yolov8"
MODEL_PATH = os.path.join(BASE_DIR, "runs/detect/train/weights/best.pt")
IMAGES_DIR = os.path.join(BASE_DIR, "high_altitude_parabola/original")
OUTPUT_DIR = os.path.join(BASE_DIR, "high_altitude_parabola/detection_results")

# 类别名称映射
CLASS_NAMES = {
    0: 'bottle',
    1: 'trashBag',
    2: 'person',
    3: 'spitball'
}

def detect_images():
    """
    检测图片并保存结果
    """
    print("=" * 60)
    print("电力设备检测程序")
    print("=" * 60)
    
    # 加载模型
    print(f"\n[1/4] 加载模型：{MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    print("✓ 模型加载成功")
    
    # 创建输出目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_output_dir = os.path.join(OUTPUT_DIR, f"run_{timestamp}")
    detected_images_dir = os.path.join(run_output_dir, "detected_images")
    os.makedirs(detected_images_dir, exist_ok=True)
    print(f"\n[2/4] 输出目录：{run_output_dir}")
    
    # 获取所有图片
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
    image_files = [
        f for f in os.listdir(IMAGES_DIR) 
        if os.path.splitext(f.lower())[1] in image_extensions
    ]
    
    if not image_files:
        print(f"\n❌ 在 {IMAGES_DIR} 目录下没有找到图片文件")
        return
    
    print(f"\n[3/4] 找到 {len(image_files)} 张图片，开始检测...")
    print("-" * 60)
    
    # 检测结果统计
    detection_results = []
    total_detections = 0
    class_stats = {name: 0 for name in CLASS_NAMES.values()}
    
    # 逐张检测
    for idx, img_name in enumerate(image_files, 1):
        img_path = os.path.join(IMAGES_DIR, img_name)
        print(f"[{idx}/{len(image_files)}] 处理：{img_name}")
        
        # 执行检测
        results = model(img_path, conf=0.25, iou=0.45)
        result = results[0]
        
        # 保存带框的图片
        output_img_path = os.path.join(detected_images_dir, f"detected_{img_name}")
        result.save(output_img_path)
        
        # 解析检测结果
        boxes = result.boxes
        detections = []
        
        if len(boxes) > 0:
            for box in boxes:
                # 获取边界框坐标
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                
                # 获取类别和置信度
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                class_name = CLASS_NAMES.get(cls_id, f"class_{cls_id}")
                
                detections.append({
                    'class_id': cls_id,
                    'class_name': class_name,
                    'confidence': round(conf, 4),
                    'bbox': {
                        'x1': round(x1, 2),
                        'y1': round(y1, 2),
                        'x2': round(x2, 2),
                        'y2': round(y2, 2)
                    }
                })
                
                # 更新统计
                class_stats[class_name] += 1
                total_detections += 1
        
        # 记录结果
        detection_results.append({
            'image_name': img_name,
            'image_path': img_path,
            'output_image': output_img_path,
            'detection_count': len(detections),
            'detections': detections
        })
        
        if len(detections) > 0:
            det_str = ", ".join([f"{d['class_name']}({d['confidence']:.2f})" for d in detections])
            print(f"  ✓ 检测到 {len(detections)} 个目标：{det_str}")
        else:
            print(f"  - 未检测到目标")
    
    # 保存详细检测结果为 JSON
    results_json_path = os.path.join(run_output_dir, "detection_results.json")
    with open(results_json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'model_path': MODEL_PATH,
            'detection_time': timestamp,
            'total_images': len(image_files),
            'total_detections': total_detections,
            'class_statistics': class_stats,
            'results': detection_results
        }, f, ensure_ascii=False, indent=2)
    
    # 打印总结报告
    print("\n" + "=" * 60)
    print("检测完成！")
    print("=" * 60)
    print(f"\n📊 统计信息:")
    print(f"   总图片数：{len(image_files)}")
    print(f"   总检测目标数：{total_detections}")
    print(f"\n📈 各类别检测数量:")
    for class_name, count in class_stats.items():
        if count > 0:
            print(f"   - {class_name}: {count} 个")
    print(f"\n💾 结果已保存到:")
    print(f"   检测图片：{detected_images_dir}")
    print(f"   详细记录：{results_json_path}")
    print(f"\n✅ 程序执行完毕！")

if __name__ == "__main__":
    try:
        detect_images()
    except Exception as e:
        print(f"\n❌ 发生错误：{str(e)}")
        import traceback
        traceback.print_exc()
