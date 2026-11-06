from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from IPython.display import Image
from imutils import paths
import numpy as np
import cv2
import os
from sklearn.metrics import f1_score
def extract_histogram(image, bins=(8, 8, 8)):
    hist = cv2.calcHist([image], [0, 1, 2], None, bins, [0, 256, 0, 256, 0, 256 ])
    cv2.normalize(hist, hist)
    return hist.flatten()
imagePaths = sorted(list(paths.list_images('train')))
data = []
labels = []

for (i, imagePath) in enumerate(imagePaths):
    imageP = cv2.imread(imagePath, 1)
    label = imagePath.split(os.path.sep)[-1].split(".")[0]
    hist = extract_histogram(imageP)
    data.append(hist)
    labels.append(label)

le = LabelEncoder()
labels = le.fit_transform(labels)
print(labels[0])
Image(filename=imagePaths[0])

(trainData, testData, trainLabels, testLabels) = train_test_split(
    np.array(data), labels, test_size=0.25, random_state=2
)

model = LinearSVC(random_state=2, C=0.94, loss='hinge') 
model.fit(trainData, trainLabels)

print(f"Коэффициент theta_130: {round(model.coef_[0][130], 2)}")
print(f"Коэффициент theta_0 (первый): {round(model.coef_[0][0], 2)}") 
predictions = model.predict(testData)
print(classification_report(testLabels, predictions, target_names=le.classes_, digits=2))

macro_f1 = f1_score(testLabels, predictions, average='macro')
print(f"Среднее значение метрик F1 (Macro-F1): {round(macro_f1, 2)}")

def predict_exact_file(file_path):
    img = cv2.imread(file_path)
    if img is not None:
        hist = extract_histogram(img).reshape(1, -1)
        pred = model.predict(hist)[0]
        print(f"Файл {file_path} -> Класс: {pred} ({le.inverse_transform([pred])[0]})")
    else:
        print(f"Файл {file_path} не найден!")
predict_exact_file('prediction/dog.12496.jpg')
predict_exact_file('prediction/cat.12491.jpg')
predict_exact_file('prediction/dog.12499.jpg')
predict_exact_file('prediction/cat.12493.jpg')
