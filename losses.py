"""
losses.py — Funções de perda (Loss functions)
"""
import numpy as np
from activations import Activation_Softmax


class Loss:
    """Classe base para todas as loss functions."""

    def regularization_loss(self, layer):
        """Calcula a perda de regularização L1 e L2 de uma camada."""
        reg_loss = 0.0

        if layer.weight_regularizer_l1 > 0:
            reg_loss += layer.weight_regularizer_l1 * np.sum(np.abs(layer.weights))
        if layer.weight_regularizer_l2 > 0:
            reg_loss += layer.weight_regularizer_l2 * np.sum(layer.weights ** 2)
        if layer.bias_regularizer_l1 > 0:
            reg_loss += layer.bias_regularizer_l1 * np.sum(np.abs(layer.biases))
        if layer.bias_regularizer_l2 > 0:
            reg_loss += layer.bias_regularizer_l2 * np.sum(layer.biases ** 2)

        return reg_loss

    def calculate(self, output, y):
        """Média da loss sobre todas as amostras."""
        sample_losses = self.forward(output, y)
        return np.mean(sample_losses)


class Loss_CategoricalCrossentropy(Loss):
    """
    Cross-Entropy Categórica.

    Mede quão longe a distribuição prevista está da distribuição real.
    Suporta labels inteiros (sparse) e one-hot.
    """

    def forward(self, y_pred, y_true):
        samples = len(y_pred)
        # Clipa para evitar log(0) = -inf
        y_pred_clipped = np.clip(y_pred, 1e-7, 1 - 1e-7)

        # Sparse labels: [0, 1, 2, ...]
        if len(y_true.shape) == 1:
            correct_confidences = y_pred_clipped[range(samples), y_true]
        # One-hot labels: [[1,0,0], [0,1,0], ...]
        else:
            correct_confidences = np.sum(y_pred_clipped * y_true, axis=1)

        return -np.log(correct_confidences)

    def backward(self, dvalues, y_true):
        samples = len(dvalues)
        labels = len(dvalues[0])

        # Converte sparse para one-hot se necessário
        if len(y_true.shape) == 1:
            y_true = np.eye(labels)[y_true]

        # Gradiente: -y / y_hat, normalizado pelo número de amostras
        self.dinputs = -y_true / dvalues
        self.dinputs = self.dinputs / samples


class Activation_Softmax_Loss_CategoricalCrossentropy:
    """
    Softmax + Cross-Entropy combinados para o backward pass.

    Por que combinar?
    -----------------
    O gradiente combinado simplifica para: dL/dz_i = y_hat_i - y_i
    (probabilidade prevista menos classe real). Isso é:
      - Numericamente mais estável
      - Muito mais eficiente computacionalmente

    Use sempre que sua última camada for Softmax + CrossEntropy.
    O Model() detecta isso automaticamente.
    """

    def __init__(self):
        self.activation = Activation_Softmax()
        self.loss = Loss_CategoricalCrossentropy()

    def forward(self, inputs, y_true):
        self.activation.forward(inputs)
        self.output = self.activation.output
        return self.loss.calculate(self.output, y_true)

    def backward(self, dvalues, y_true):
        """
        Gradiente simplificado: (y_hat - y) / n
        dvalues aqui são as probabilidades do Softmax.
        """
        samples = len(dvalues)

        # Converte one-hot para sparse se necessário
        if len(y_true.shape) == 2:
            y_true = np.argmax(y_true, axis=1)

        self.dinputs = dvalues.copy()
        # Subtrai 1 na posição da classe correta
        self.dinputs[range(samples), y_true] -= 1
        # Normaliza
        self.dinputs = self.dinputs / samples
