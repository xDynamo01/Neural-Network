"""
train.py — Script de treino principal

Treina uma rede neural no dataset espiral (3 classes)
usando o mini-framework e o otimizador Adam.
"""

import matplotlib.pyplot as plt
import numpy as np
import nnfs
from nnfs.datasets import spiral_data

from activations import Activation_ReLU, Activation_Softmax
from layers import Layer_Dense, Layer_Dropout
from losses import Loss_CategoricalCrossentropy
from model import Model
from optimizers import Optimizer_Adam

nnfs.init()

# ── Dados ─────────────────────────────────────────────────────────────────────
X, y = spiral_data(samples=100, classes=3)

# ── Arquitetura ───────────────────────────────────────────────────────────────
model = Model()
model.add(Layer_Dense(2, 512, weight_regularizer_l2=5e-4, bias_regularizer_l2=5e-4))
model.add(Activation_ReLU())
model.add(Layer_Dropout(0.1))   # descarta 10% dos neurônios por iteração
model.add(Layer_Dense(512, 3))
model.add(Activation_Softmax())

model.set(
    loss=Loss_CategoricalCrossentropy(),
    optimizer=Optimizer_Adam(learning_rate=0.05, decay=5e-5),
)

model.summary()

# ── Treino ────────────────────────────────────────────────────────────────────
print("\nIniciando treino...\n")
loss_history, acc_history = model.train(X, y, epochs=1000, print_every=100)

# ── Salvar modelo ─────────────────────────────────────────────────────────────
model.save("model.pkl")

# ── Avaliação final ───────────────────────────────────────────────────────────
print("\n── Avaliação no conjunto de treino ──")
model.evaluate(X, y)

# ── Visualização da fronteira de decisão ──────────────────────────────────────
x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
xx, yy = np.meshgrid(
    np.arange(x_min, x_max, 0.01),
    np.arange(y_min, y_max, 0.01),
)

grid = np.c_[xx.ravel(), yy.ravel()]
Z, _ = model.predict(grid)
Z = Z.reshape(xx.shape)

plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, Z, alpha=0.4, cmap="brg")
plt.scatter(X[:, 0], X[:, 1], c=y, s=40, cmap="brg", edgecolors="k")
plt.title("Fronteira de Decisão — Adam + Dropout + L2")
plt.tight_layout()
plt.show()
