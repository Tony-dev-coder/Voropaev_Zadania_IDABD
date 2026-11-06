import pandas as pd
import matplotlib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import precision_score, recall_score, f1_score

df = pd.read_csv('360T.csv')
# print(df)
# plt.hist(df['class'],bins= 2)
# plt.show()
X_train, X_test, y_train, y_test = train_test_split(df.iloc[:,:-1], df.iloc[:,-1], 
                                                    test_size=0.3, random_state=65, stratify = df.iloc[:,-1])
sc = StandardScaler()
X_train_scaled = sc.fit_transform(X_train)
X_test_scaled = sc.transform(X_test)

mlp = MLPClassifier(random_state=65, 
                    hidden_layer_sizes=(31,10), 
                    activation='logistic', 
                    max_iter=1000, 
                   )
mlp.fit(X_train_scaled, y_train)
# plt.plot(mlp.loss_curve_)
# plt.show()
y_mlp_pred = mlp.predict(X_test_scaled)
y_mlp_pred
# print(classification_report(y_test, y_mlp_pred, digits=3))
# print(X_test.head())

test_obj = X_test.iloc[[0]]
test_obj = sc.transform(test_obj)
# print("Assigned class: ",mlp.predict(test_obj))

precision = precision_score(y_test, y_mlp_pred, average='macro')
recall = recall_score(y_test, y_mlp_pred, average='macro')
f1 = f1_score(y_test, y_mlp_pred, average='macro')

print(f"Precision (macro avg): {precision:.3f}")
print(f"Recall (macro avg): {recall:.3f}")
print(f"F-score (macro avg): {f1:.3f}")

print("\n Предсказания для тестовых объектов ")
objects_1 = ['Object_1_1.csv', 'Object_1_2.csv', 'Object_1_3.csv', 'Object_1_4.csv']

for obj_file in objects_1:
    obj_data = pd.read_csv(obj_file)
    obj_scaled = sc.transform(obj_data)
    pred_class = mlp.predict(obj_scaled)
    print(f"{obj_file} Предсказанный класс: {pred_class[0]}")