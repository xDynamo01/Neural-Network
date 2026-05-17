"""
cd.py — Exploração do dataset espiral

Script de exploração para entender como o dataset é gerado.
"""

import matplotlib.pyplot as plt
import numpy as np

np.random.seed(0)


def create_data(points, classes):
    X = np.zeros((points * classes, 2))
    y = np.zeros(points * classes, dtype="uint8")

    for class_number in range(classes):
        ix = range(points * class_number, points * (class_number + 1))
        r = np.linspace(0.0, 1, points)
        t = (
            np.linspace(class_number * 4, (class_number + 1) * 4, points)
            + np.random.randn(points) * 0.2
        )
        X[ix] = np.c_[r * np.sin(t * 2.5), r * np.cos(t * 2.5)]
        y[ix] = class_number

    return X, y


X, y = create_data(100, 3)

# ✅ Corrigido: X[:, 0] e X[:, 1] para acessar colunas, não slices de linhas
plt.figure(figsize=(6, 5))
plt.scatter(X[:, 0], X[:, 1], c=y, cmap="brg", edgecolors="k", s=30)
plt.title("Dataset Espiral — 3 Classes")
plt.xlabel("x1")
plt.ylabel("x2")
plt.tight_layout()
plt.show()
