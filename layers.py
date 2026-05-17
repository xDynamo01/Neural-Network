"""
layers.py — Dense and Dropout layers
"""
import numpy as np


class Layer_Dense:
    """
    Fully connected (dense) layer.

    Parâmetros de regularização (L1 e L2) são opcionais.
    Regularização ajuda a evitar overfitting penalizando pesos grandes.
    """

    def __init__(
        self,
        n_inputs,
        n_neurons,
        weight_regularizer_l1=0,
        weight_regularizer_l2=0,
        bias_regularizer_l1=0,
        bias_regularizer_l2=0,
    ):
        # Inicializa pesos com escala pequena para estabilidade
        self.weights = 0.01 * np.random.randn(n_inputs, n_neurons)
        self.biases = np.zeros((1, n_neurons))

        self.weight_regularizer_l1 = weight_regularizer_l1
        self.weight_regularizer_l2 = weight_regularizer_l2
        self.bias_regularizer_l1 = bias_regularizer_l1
        self.bias_regularizer_l2 = bias_regularizer_l2

    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.dot(inputs, self.weights) + self.biases

    def backward(self, dvalues):
        # Gradientes dos pesos e bias
        self.dweights = np.dot(self.inputs.T, dvalues)
        self.dbiases = np.sum(dvalues, axis=0, keepdims=True)

        # Gradiente L1 para pesos
        if self.weight_regularizer_l1 > 0:
            dL1 = np.ones_like(self.weights)
            dL1[self.weights < 0] = -1
            self.dweights += self.weight_regularizer_l1 * dL1

        # Gradiente L2 para pesos
        if self.weight_regularizer_l2 > 0:
            self.dweights += 2 * self.weight_regularizer_l2 * self.weights

        # Gradiente L1 para bias
        if self.bias_regularizer_l1 > 0:
            dL1 = np.ones_like(self.biases)
            dL1[self.biases < 0] = -1
            self.dbiases += self.bias_regularizer_l1 * dL1

        # Gradiente L2 para bias
        if self.bias_regularizer_l2 > 0:
            self.dbiases += 2 * self.bias_regularizer_l2 * self.biases

        # Gradiente para a camada anterior
        self.dinputs = np.dot(dvalues, self.weights.T)


class Layer_Dropout:
    """
    Dropout — desativa neurônios aleatoriamente durante o treino.

    Parâmetro `rate` = fração de neurônios a DESATIVAR.
    Ex: rate=0.1 desativa 10% dos neurônios.

    Durante a predição (training=False), passa os inputs sem alteração.
    """

    def __init__(self, rate):
        # Guardamos a taxa de MANTER (1 - rate)
        self.rate = 1 - rate

    def forward(self, inputs, training=True):
        self.inputs = inputs

        if not training:
            self.output = inputs.copy()
            return

        # Gera máscara binária e escala para manter a esperança
        self.binary_mask = (
            np.random.binomial(1, self.rate, size=inputs.shape) / self.rate
        )
        self.output = inputs * self.binary_mask

    def backward(self, dvalues):
        # Aplica a mesma máscara do forward
        self.dinputs = dvalues * self.binary_mask
