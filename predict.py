"""
predict.py — Carrega um modelo salvo e faz predições

Execute após train.py para demonstrar que o modelo foi
salvo e recarregado corretamente.
"""

import numpy as np
import nnfs
from nnfs.datasets import spiral_data

from model import Model

nnfs.init()

# ── Carregar modelo ───────────────────────────────────────────────────────────
model = Model.load("model.pkl")

# ── Carregar dados ────────────────────────────────────────────────────────────
X, y = spiral_data(samples=100, classes=3)

# ── Avaliação ─────────────────────────────────────────────────────────────────
print("\n── Avaliação do modelo carregado ──")
accuracy, loss = model.evaluate(X, y)

# ── Predições detalhadas ──────────────────────────────────────────────────────
predictions, probabilities = model.predict(X)

print(f"\nPredições   (10 primeiras): {predictions[:10]}")
print(f"Classes reais (10 primeiras): {y[:10]}")

print("\nProbabilidades (3 primeiras amostras):")
for i in range(3):
    p = probabilities[i]
    print(
        f"  Amostra {i+1}: "
        f"Classe 0 = {p[0]:.3f} | "
        f"Classe 1 = {p[1]:.3f} | "
        f"Classe 2 = {p[2]:.3f}  → previsto: {predictions[i]}, real: {y[i]}"
    )
