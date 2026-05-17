"""
optimizers.py — Algoritmos de otimização

SGD → simples, com suporte a momentum e decay
RMSProp → escala o gradiente por uma média do quadrado dos gradientes passados
Adam → combina momentum + RMSProp, mais robusto e amplamente usado
"""
import numpy as np


class Optimizer_SGD:
    """
    SGD — Stochastic Gradient Descent com momentum e learning rate decay.

    Momentum acelera o treino acumulando direções consistentes do gradiente.
    Decay reduz o learning rate ao longo do tempo para convergência fina.
    """

    def __init__(self, learning_rate=1.0, decay=0.0, momentum=0.0):
        self.learning_rate = learning_rate
        self.current_learning_rate = learning_rate
        self.decay = decay
        self.iterations = 0
        self.momentum = momentum

    def pre_update_params(self):
        if self.decay:
            self.current_learning_rate = self.learning_rate * (
                1.0 / (1.0 + self.decay * self.iterations)
            )

    def update_params(self, layer):
        if self.momentum:
            # Inicializa momentums na primeira vez
            if not hasattr(layer, "weight_momentums"):
                layer.weight_momentums = np.zeros_like(layer.weights)
                layer.bias_momentums = np.zeros_like(layer.biases)

            weight_updates = (
                self.momentum * layer.weight_momentums
                - self.current_learning_rate * layer.dweights
            )
            layer.weight_momentums = weight_updates

            bias_updates = (
                self.momentum * layer.bias_momentums
                - self.current_learning_rate * layer.dbiases
            )
            layer.bias_momentums = bias_updates
        else:
            weight_updates = -self.current_learning_rate * layer.dweights
            bias_updates = -self.current_learning_rate * layer.dbiases

        layer.weights += weight_updates
        layer.biases += bias_updates

    def post_update_params(self):
        self.iterations += 1


class Optimizer_RMSProp:
    """
    RMSProp — Root Mean Squared Propagation.

    Adapta o learning rate para cada parâmetro com base na média
    dos quadrados dos gradientes recentes (via média exponencial).
    """

    def __init__(self, learning_rate=0.001, decay=0.0, epsilon=1e-7, rho=0.9):
        self.learning_rate = learning_rate
        self.current_learning_rate = learning_rate
        self.decay = decay
        self.iterations = 0
        self.epsilon = epsilon
        self.rho = rho

    def pre_update_params(self):
        if self.decay:
            self.current_learning_rate = self.learning_rate * (
                1.0 / (1.0 + self.decay * self.iterations)
            )

    def update_params(self, layer):
        if not hasattr(layer, "weight_cache"):
            layer.weight_cache = np.zeros_like(layer.weights)
            layer.bias_cache = np.zeros_like(layer.biases)

        # Média exponencial dos quadrados dos gradientes
        layer.weight_cache = (
            self.rho * layer.weight_cache + (1 - self.rho) * layer.dweights ** 2
        )
        layer.bias_cache = (
            self.rho * layer.bias_cache + (1 - self.rho) * layer.dbiases ** 2
        )

        layer.weights -= (
            self.current_learning_rate
            * layer.dweights
            / (np.sqrt(layer.weight_cache) + self.epsilon)
        )
        layer.biases -= (
            self.current_learning_rate
            * layer.dbiases
            / (np.sqrt(layer.bias_cache) + self.epsilon)
        )

    def post_update_params(self):
        self.iterations += 1


class Optimizer_Adam:
    """
    Adam — Adaptive Moment Estimation.

    Combina a ideia de momentum (1º momento) com RMSProp (2º momento)
    e aplica correção de viés para as primeiras iterações.

    É o otimizador mais utilizado na prática.

    Parâmetros recomendados (defaults do paper original):
        beta_1 = 0.9
        beta_2 = 0.999
        epsilon = 1e-7
    """

    def __init__(
        self,
        learning_rate=0.001,
        decay=0.0,
        epsilon=1e-7,
        beta_1=0.9,
        beta_2=0.999,
    ):
        self.learning_rate = learning_rate
        self.current_learning_rate = learning_rate
        self.decay = decay
        self.iterations = 0
        self.epsilon = epsilon
        self.beta_1 = beta_1
        self.beta_2 = beta_2

    def pre_update_params(self):
        if self.decay:
            self.current_learning_rate = self.learning_rate * (
                1.0 / (1.0 + self.decay * self.iterations)
            )

    def update_params(self, layer):
        # Inicializa momentums e cache na primeira vez
        if not hasattr(layer, "weight_cache"):
            layer.weight_momentums = np.zeros_like(layer.weights)
            layer.weight_cache = np.zeros_like(layer.weights)
            layer.bias_momentums = np.zeros_like(layer.biases)
            layer.bias_cache = np.zeros_like(layer.biases)

        # ── 1º momento (momentum) ────────────────────────────────────────
        layer.weight_momentums = (
            self.beta_1 * layer.weight_momentums + (1 - self.beta_1) * layer.dweights
        )
        layer.bias_momentums = (
            self.beta_1 * layer.bias_momentums + (1 - self.beta_1) * layer.dbiases
        )

        # Correção de viés do 1º momento
        t = self.iterations + 1
        weight_momentums_corrected = layer.weight_momentums / (1 - self.beta_1 ** t)
        bias_momentums_corrected = layer.bias_momentums / (1 - self.beta_1 ** t)

        # ── 2º momento (cache) ───────────────────────────────────────────
        layer.weight_cache = (
            self.beta_2 * layer.weight_cache + (1 - self.beta_2) * layer.dweights ** 2
        )
        layer.bias_cache = (
            self.beta_2 * layer.bias_cache + (1 - self.beta_2) * layer.dbiases ** 2
        )

        # Correção de viés do 2º momento
        weight_cache_corrected = layer.weight_cache / (1 - self.beta_2 ** t)
        bias_cache_corrected = layer.bias_cache / (1 - self.beta_2 ** t)

        # ── Atualização ──────────────────────────────────────────────────
        layer.weights -= (
            self.current_learning_rate
            * weight_momentums_corrected
            / (np.sqrt(weight_cache_corrected) + self.epsilon)
        )
        layer.biases -= (
            self.current_learning_rate
            * bias_momentums_corrected
            / (np.sqrt(bias_cache_corrected) + self.epsilon)
        )

    def post_update_params(self):
        self.iterations += 1
