"""
activations.py — Funções de ativação
"""
import numpy as np


class Activation_ReLU:
    """
    ReLU: f(x) = max(0, x)
    Mais usada em camadas ocultas. Rápida e evita o vanishing gradient.
    """

    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.maximum(0, inputs)

    def backward(self, dvalues):
        self.dinputs = dvalues.copy()
        # Zera o gradiente onde a entrada era <= 0
        self.dinputs[self.inputs <= 0] = 0


class Activation_Sigmoid:
    """
    Sigmoid: f(x) = 1 / (1 + e^(-x))
    Útil para classificação binária. Sofre com vanishing gradient em redes profundas.
    """

    def forward(self, inputs):
        self.inputs = inputs
        self.output = 1 / (1 + np.exp(-inputs))

    def backward(self, dvalues):
        # Derivada: sigmoid(x) * (1 - sigmoid(x))
        self.dinputs = dvalues * (1 - self.output) * self.output


class Activation_Tanh:
    """
    Tanh: f(x) = (e^x - e^(-x)) / (e^x + e^(-x))
    Saída entre -1 e 1. Melhor que Sigmoid em camadas ocultas na maioria dos casos.
    """

    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.tanh(inputs)

    def backward(self, dvalues):
        # Derivada: 1 - tanh²(x)
        self.dinputs = dvalues * (1 - self.output ** 2)


class Activation_Leaky_ReLU:
    """
    Leaky ReLU: f(x) = x se x > 0, alpha*x caso contrário.
    Resolve o problema do "neurônio morto" do ReLU padrão.
    """

    def __init__(self, alpha=0.01):
        self.alpha = alpha

    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.where(inputs > 0, inputs, self.alpha * inputs)

    def backward(self, dvalues):
        self.dinputs = dvalues.copy()
        self.dinputs[self.inputs <= 0] *= self.alpha


class Activation_Softmax:
    """
    Softmax — converte logits em probabilidades que somam 1.
    Usada na camada de saída para classificação multiclasse.

    Subtrai o máximo antes de calcular exp para estabilidade numérica.
    """

    def forward(self, inputs):
        self.inputs = inputs
        # Subtrai o max por linha (estabilidade numérica)
        exp_values = np.exp(inputs - np.max(inputs, axis=1, keepdims=True))
        self.output = exp_values / np.sum(exp_values, axis=1, keepdims=True)

    def backward(self, dvalues):
        """
        Backward completo via Jacobiana do Softmax.
        Em prática, use Activation_Softmax_Loss_CategoricalCrossentropy
        para um gradiente muito mais eficiente.
        """
        self.dinputs = np.empty_like(dvalues)

        for index, (single_output, single_dvalues) in enumerate(
            zip(self.output, dvalues)
        ):
            single_output = single_output.reshape(-1, 1)
            jacobian = np.diagflat(single_output) - np.dot(
                single_output, single_output.T
            )
            self.dinputs[index] = np.dot(jacobian, single_dvalues)
