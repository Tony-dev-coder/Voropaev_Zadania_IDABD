import os
from ultralytics import YOLO
from PIL import Image
import numpy as np


model = YOLO('yolov8n.pt')

ground_truth = {
    '0.jpg': 5,
    '8.jpg': 3,
    '20.jpg': 4,
    '22.jpg': 4,
    '24.jpg': 4,
    '28.jpg': 5,
    '30.jpg': 4,
    '31.jpg': 6,
    '34.jpg': 4,
    '39.jpg': 4
}

image_files = list(ground_truth.keys())

total_tp = 0
total_fp = 0
total_fn = 0

print(f"{'Файл':<10} | {'Реально':<8} | {'Найдено':<8} | {'TP':<4} | {'FP':<4} | {'FN':<4}")

for img_name in image_files:
    if not os.path.exists(img_name):
        continue

    img = np.array(Image.open(img_name).convert('RGB'))  
    results = model(img, conf=0.5, verbose=False)[0]

    detected_persons = sum(1 for box in results.boxes if int(box.cls[0]) == 0)
    
    actual_persons = ground_truth[img_name]

    tp = min(detected_persons, actual_persons)
    
    fp = max(0, detected_persons - actual_persons)
    
    fn = max(0, actual_persons - detected_persons)

    total_tp += tp
    total_fp += fp
    total_fn += fn

    print(f"{img_name:<10} | {actual_persons:<8} | {detected_persons:<8} | {tp:<4} | {fp:<4} | {fn:<4}")

precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

print("\nМАТРИЦА ОШИБОК (ИТОГО):")
print(f"TP (True Positive)  = {total_tp}")
print(f"FP (False Positive) = {total_fp}")
print(f"FN (False Negative) = {total_fn}")
print(f"TN (True Negative)  = 0 (по условию задания)")
print("\nМЕТРИКИ:")
print(f"Precision (Точность): {precision:.3f}")
print(f"Recall (Полнота):     {recall:.3f}")
print(f"F1-мера:              {f1:.3f}")