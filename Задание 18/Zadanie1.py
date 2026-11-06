import numpy as np
from sklearn.decomposition import PCA
from sklearn import datasets
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
df = pd.read_csv('71_36.csv', header=None)
X = df.values
#print(X[0])
#plt.imshow(X[0].reshape([8,8]), cmap='Greys_r')
#plt.show()

pca = PCA(n_components=10, svd_solver='full')
X_transformed = pca.fit_transform(X) 
print(f"Координата 1-го объекта относительно 1-й ГК = {X_transformed[0, 0]:.3f}")
print(f"Координата 1-го объекта относительно 2-й ГК = {X_transformed[0, 1]:.3f}")

variance_ratio_2 = np.sum(pca.explained_variance_ratio_[:2])
print(f"Доля объясненной дисперсии (первые две ГК) = {variance_ratio_2:.3f}")

cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
n_components_85 = np.argmax(cumulative_variance > 0.85) + 1
print(f"Количество ГК для дисперсии > 0.85 = {n_components_85}")

plt.scatter(X_transformed[:, 0], X_transformed[:, 1], edgecolors='k')
plt.title("Визуализация первых двух ГК (посчитайте группы точек)")
plt.xlabel("ГК 1")
plt.ylabel("ГК 2")
plt.grid(True)
plt.show()
