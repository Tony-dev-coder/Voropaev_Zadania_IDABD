import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0' 
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.getcwd(), "Mask_RCNN"))

from mrcnn.config import Config
import mrcnn.model as modellib
from mrcnn import visualize

class MaskRCNNConfig(Config):
    NAME = "coco_pretrained_model_config"
    GPU_COUNT = 1
    IMAGES_PER_GPU = 1
    DETECTION_MIN_CONFIDENCE = 0.5
    NUM_CLASSES = 81

config = MaskRCNNConfig()
model = modellib.MaskRCNN(mode="inference", model_dir=os.getcwd(), config=config)
model.load_weights("mask_rcnn_coco.h5", by_name=True)

image = cv2.imread("image.jpg")

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

results = model.detect([image_rgb], verbose=0)
r = results[0]

class_names = ['BG', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush']

max_area = 0
best_idx = -1

for i in range(r['masks'].shape[-1]):
    mask = r['masks'][:, :, i]
    area = np.sum(mask) 
    if area > max_area:
        max_area = area
        best_idx = i

if best_idx != -1:
    best_class_id = r['class_ids'][best_idx]
    best_class_name = class_names[best_class_id]
    best_score = r['scores'][best_idx]
    
    y1, x1, y2, x2 = r['rois'][best_idx]
    width = x2 - x1
    height = y2 - y1
    
    total_image_area = image.shape[0] * image.shape[1]
    relative_area = max_area / total_image_area
    print(f"1. Вероятность (округлить до тысячных): {best_score:.3f}")
    print(f"2. Доля площади маски (округлить до тысячных): {relative_area:.3f}")
    print(f"3. Метка класса (строчными без пробелов): {best_class_name.lower()}")
    print("4. Границы прямоугольника (в пикселях):")
    print(f"   - Координата X (левого верхнего угла): {x1}")
    print(f"   - Координата Y (левого верхнего угла): {y1}")
    print(f"   - Ширина: {width}")
    print(f"   - Высота: {height}")
    visualize.display_instances(image_rgb, r['rois'], r['masks'], r['class_ids'], class_names, r['scores'])
    plt.savefig("result_donuts.jpg", bbox_inches='tight')
