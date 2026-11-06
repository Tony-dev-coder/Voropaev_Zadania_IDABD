import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
DATA = pd.read_csv("kmeans.csv", delimiter=';', index_col='Object')
coords = DATA.drop('Cluster', axis=1)
centroid = np.array([[5.5, 11.5], [10.57, 7.57], [7.5, 15.0]])
kmeans = KMeans(n_clusters=3, init=centroid, max_iter=100, n_init=1)
model = kmeans.fit(coords)
model.labels_.tolist()
alldistances = kmeans.fit_transform(coords)
print(alldistances)

final_clusters = model.labels_
print("\n Распределение объектов по кластерам ")
for obj_id, cluster in zip(DATA.index, final_clusters):
    print(f"Object {obj_id} -> Cluster {cluster}")

distances_to_c0 = alldistances[:, 0]
c0_objects_distances = distances_to_c0[final_clusters == 0]
mean_dist_c0 = np.mean(c0_objects_distances)
print("\n Среднее расстояние для кластера 0")
print(f"{mean_dist_c0:.3f}")
