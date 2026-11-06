import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
train_data = pd.read_csv("Task_data.csv", delimiter=',', index_col='id')
X = pd.DataFrame(train_data.drop(['Class'], axis=1))
y = pd.DataFrame(train_data['Class']).values.ravel()
neigh = KNeighborsClassifier(n_neighbors=3, p=2)
neigh.fit(X,y)
NewObject = [74, 92]
print('Назначенный класс ', neigh.predict([NewObject]))
print('Расстояние до соседей и их идентификаторы ',neigh.kneighbors([NewObject]))
neigh_manhattan = KNeighborsClassifier(n_neighbors=3, p=1)
neigh_manhattan.fit(X,y)
print('Назначенный класс для метрики городских кварталов', neigh_manhattan.predict([NewObject]))
print('Расстояние до соседей и их идентификаторы для метрики городских кварталов',neigh_manhattan.kneighbors([NewObject]))