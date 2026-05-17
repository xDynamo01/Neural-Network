"""
log.py — Exploração da Cross-Entropy e logaritmo natural

Demonstra intuitivamente como a Cross-Entropy penaliza
predições erradas e recompensa predições corretas e confiantes.
"""

import math

# ── Logaritmo natural ─────────────────────────────────────────────────────────
# Se e^x = b, então x = ln(b)
# ln(e^1.648) ≈ 1.648 → e^1.648 ≈ 5.2

b = 5.2
print(f"ln({b}) = {math.log(b):.4f}")
print(f"e^{math.log(b):.4f} ≈ {math.e ** math.log(b):.4f}\n")

# ── Cross-Entropy manual ──────────────────────────────────────────────────────
# Loss = -sum(y_true * log(y_pred))
# Quanto mais perto de 1 a probabilidade da classe correta, menor a loss.

softmax_outputs = [0.7, 0.1, 0.2]
target_outputs = [1, 0, 0]  # classe correta = 0

loss = -(
    math.log(softmax_outputs[0]) * target_outputs[0]
    + math.log(softmax_outputs[1]) * target_outputs[1]
    + math.log(softmax_outputs[2]) * target_outputs[2]
)

print(f"Predição: {softmax_outputs}  |  Classe real: {target_outputs}")
print(f"Cross-Entropy loss: {loss:.4f}")

# Atalho: como target_outputs[1] e [2] são 0, apenas o log da classe correta importa
loss_shortcut = -math.log(softmax_outputs[0])
print(f"Atalho -log(p_correta): {loss_shortcut:.4f}\n")

# ── Intuição: confiança vs. loss ──────────────────────────────────────────────
print("Confiança na classe certa → Loss")
for confidence in [0.9, 0.7, 0.5, 0.3, 0.1, 0.01]:
    print(f"  p = {confidence:.2f}  →  loss = {-math.log(confidence):.4f}")
