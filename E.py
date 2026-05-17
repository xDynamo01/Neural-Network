"""
E.py — Exploração do Softmax

Demonstra como o Softmax converte logits em probabilidades.
"""

import numpy as np
import nnfs

nnfs.init()

layer_outputs = [
    [4.8, 1.21, 2.385],
    [8.9, -1.81, 0.2],
    [1.41, 1.051, 0.026],
]

exp_values = np.exp(layer_outputs)

# ✅ Corrigido: divide por np.sum(exp_values, ...) — não por layer_outputs
norm_values = exp_values / np.sum(exp_values, axis=1, keepdims=True)

print("Probabilidades (Softmax):")
print(np.round(norm_values, 4))

print("\nSoma de cada linha (deve ser 1.0):")
print(np.sum(norm_values, axis=1))
