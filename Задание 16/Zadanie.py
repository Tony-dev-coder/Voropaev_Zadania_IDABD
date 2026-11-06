import pandas as pd
import matplotlib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import export_graphviz
import graphviz
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score

df = pd.read_csv('diabetes.csv') 
task_data = df.head(690)
print("Количество строк класса 0 = ", len(task_data[task_data['Outcome'] == 0]))

train = task_data.head(int(len(task_data)*0.8))
test = task_data.tail(int(len(task_data)*0.2))
features = list(train.columns[:8])
x = train[features]
y = train['Outcome']
tree = DecisionTreeClassifier(criterion='entropy', 
                              min_samples_leaf=10, 
                              max_leaf_nodes=20, 
                              random_state=2020)
clf=tree.fit(x, y)
columns = list(x.columns)
export_graphviz(clf, out_file='tree.dot', 
                feature_names=columns,
                class_names=['0', '1'],
                rounded = True, proportion = False, 
                precision = 2, filled = True, label='all')

with open('tree.dot') as f:
    dot_graph = f.read()
print("Глубина дерева принятия решений = ", clf.tree_.max_depth)

x = test[features]
y_true = test['Outcome']
y_pred = clf.predict(x)
print("Доля правильных ответов (Accuracy) = ", round(accuracy_score(y_true, y_pred), 2))
print("Среднее значение метрик (Macro-F1) = ", round(f1_score(y_true, y_pred, average='macro'), 2))

target_patients = [727, 710, 704, 729]
for patient_id in target_patients:
    # Передаем как DataFrame (в двойных скобках), чтобы сохранить имена признаков и избежать UserWarning
    pred = clf.predict(df.loc[[patient_id], features])[0]
    print(f"Предсказание для пациента {patient_id}: {pred}")