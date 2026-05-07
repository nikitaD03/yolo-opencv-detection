from ultralytics import YOLO
import os

def main():
    # Загружаем классификационную модель YOLOv8n-cls
    model = YOLO("yolov8n-cls.pt")

    # Проверяем структуру директорий
    if not os.path.exists("dataset/train") or not os.path.exists("dataset/val"):
        raise Exception("Создай папки dataset/train и dataset/val, а внутри папки-классы!")

    # Обучение модели
    model.train(
        data="dataset",      # YOLO сама найдёт классы по папкам
        epochs=30,
        imgsz=224,
        batch=16,
        lr0=0.001,
        pretrained=True
    )

    print("Обучение завершено! Веса: runs/classify/train/weights/best.pt")


if __name__ == "__main__":
    main()
