import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering

# Datos de ejemplo (clientes: gasto, frecuencia)
X = np.array([
    [100, 2],
    [120, 3],
    [300, 10],
    [320, 12],
    [50, 1],
    [60, 2]
])

# -------------------------
# 1. Dendrograma
# -------------------------
Z = linkage(X, method='ward')

plt.figure()
dendrogram(Z)
plt.title("Dendrograma")
plt.xlabel("Datos")
plt.ylabel("Distancia")
plt.show()

# -------------------------
# 2. Modelo jerárquico
# -------------------------
modelo = AgglomerativeClustering(n_clusters=3, linkage='ward')
labels = modelo.fit_predict(X)

# -------------------------
# 3. Gráfica de clusters
# -------------------------
plt.figure()
plt.scatter(X[:, 0], X[:, 1], c=labels)
plt.title("Clusters (Agrupación Jerárquica)")
plt.xlabel("Gasto")
plt.ylabel("Frecuencia")
plt.show()