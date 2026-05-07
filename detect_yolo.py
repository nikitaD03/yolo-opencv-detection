from ultralytics import YOLO
import cv2

# Загружаем обученную модель-классификатор
model = YOLO("runs/classify/train/weights/best.pt")  # путь к твоим весам

cap = cv2.VideoCapture(1)  # 0 — первая камера, поменяешь при необходимости

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Классификация кадра
    results = model.predict(frame)

    # Получаем предсказанный класс
    cls_id = int(results[0].probs.top1)              # индекс класса
    cls_name = results[0].names[cls_id]              # имя класса (apple, banana...)
    confidence = results[0].probs.top1conf           # уверенность

    # Рисуем текст на изображении
    text = f"{cls_name} ({confidence:.2f})"
    cv2.putText(frame, text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("YOLOv8 Fruit Classification", frame)

    # Клавиша ESC — выход
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
