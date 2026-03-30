from ultralytics import YOLO

if __name__ == '__main__':
    # 加载预训练模型并移动到 XPU
    model = YOLO("yolov8m.pt").to('cpu')
    # 开始训练，并关闭 AMP
    results = model.train(
        data="data.yaml",
        epochs=20,
        imgsz=640,
        batch=16,
        amp=False,
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        box=0.05,
        cls=0.5,
        iou=0.7,
        close_mosaic=10,
        mixup=0.2,
        copy_paste=0.3,
        val=True
    )

    # 可选：评估模型
    metrics = model.val()
