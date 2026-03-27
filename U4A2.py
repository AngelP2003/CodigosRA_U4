import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
import umap.umap_ as umap

# 1. Cargar dataset de ejemplo (Iris)
data = load_iris()
X = data.data
y = data.target

# 2. Aplicar UMAP
modelo = umap.UMAP(n_neighbors=10, min_dist=0.1, n_components=2, random_state=42)
X_reducido = modelo.fit_transform(X)

# 3. Graficar resultados
plt.scatter(X_reducido[:, 0], X_reducido[:, 1], c=y)
plt.title("Reducción de dimensionalidad con UMAP")
plt.xlabel("Componente 1")
plt.ylabel("Componente 2")
plt.show()