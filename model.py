"""
model.py — Mini-framework sequencial

Permite construir e treinar redes neurais com uma API fluente:

    model = Model()
    model.add(Layer_Dense(2, 64))
    model.add(Activation_ReLU())
    model.add(Layer_Dense(64, 3))
    model.add(Activation_Softmax())

    model.set(loss=Loss_CategoricalCrossentropy(), optimizer=Optimizer_Adam())
    model.train(X, y, epochs=1000)
    model.save("model.pkl")
"""

import copy
import pickle

import matplotlib.pyplot as plt
import numpy as np

from activations import Activation_Softmax
from layers import Layer_Dropout
from losses import (
    Activation_Softmax_Loss_CategoricalCrossentropy,
    Loss_CategoricalCrossentropy,
)


class Model:
    def __init__(self):
        self.layers = []
        self.loss = None
        self.optimizer = None
        self._softmax_loss = None  # versão combinada, se aplicável

    # ── Construção ────────────────────────────────────────────────────────

    def add(self, layer):
        """Adiciona uma camada ao modelo. Retorna self para encadeamento."""
        self.layers.append(layer)
        return self

    def set(self, *, loss, optimizer):
        """Define a loss function e o otimizador."""
        self.loss = loss
        self.optimizer = optimizer
        return self

    # ── Forward / Backward ───────────────────────────────────────────────

    def _forward(self, X, training=True):
        output = X
        for layer in self.layers:
            if isinstance(layer, Layer_Dropout):
                layer.forward(output, training=training)
            else:
                layer.forward(output)
            output = layer.output
        return output

    def _backward(self, output, y):
        if self._softmax_loss is not None:
            # Gradiente combinado: (y_hat - y) / n  →  muito mais estável
            self._softmax_loss.backward(output, y)
            dvalues = self._softmax_loss.dinputs
            # Propaga por todas as camadas exceto o último Softmax
            for layer in reversed(self.layers[:-1]):
                layer.backward(dvalues)
                dvalues = layer.dinputs
        else:
            self.loss.backward(output, y)
            dvalues = self.loss.dinputs
            for layer in reversed(self.layers):
                layer.backward(dvalues)
                dvalues = layer.dinputs

    # ── Treino ────────────────────────────────────────────────────────────

    def train(self, X, y, *, epochs=1000, print_every=100, plot=True):
        """
        Executa o loop de treino completo.

        Retorna:
            loss_history (list): loss por época
            acc_history  (list): acurácia por época
        """
        # Detecta Softmax + CrossEntropy e usa versão combinada (mais estável)
        if isinstance(self.layers[-1], Activation_Softmax) and isinstance(
            self.loss, Loss_CategoricalCrossentropy
        ):
            self._softmax_loss = Activation_Softmax_Loss_CategoricalCrossentropy()

        loss_history = []
        acc_history = []
        lr_history = []

        for epoch in range(1, epochs + 1):

            # ── Forward ──────────────────────────────────────────────────
            output = self._forward(X, training=True)

            # ── Loss ─────────────────────────────────────────────────────
            loss = self.loss.calculate(output, y)
            loss_history.append(loss)

            # Regularização (soma de todas as camadas com pesos)
            reg_loss = sum(
                self.loss.regularization_loss(layer)
                for layer in self.layers
                if hasattr(layer, "weight_regularizer_l1")
            )
            total_loss = loss + reg_loss

            # ── Acurácia ─────────────────────────────────────────────────
            predictions = np.argmax(output, axis=1)
            y_labels = y if len(y.shape) == 1 else np.argmax(y, axis=1)
            accuracy = np.mean(predictions == y_labels)
            acc_history.append(accuracy)
            lr_history.append(self.optimizer.current_learning_rate)

            if epoch % print_every == 0:
                print(
                    f"época: {epoch:5d} | "
                    f"acc: {accuracy:.3f} | "
                    f"loss: {total_loss:.4f} | "
                    f"lr: {self.optimizer.current_learning_rate:.6f}"
                )

            # ── Backward ─────────────────────────────────────────────────
            self._backward(output, y)

            # ── Atualização dos parâmetros ────────────────────────────────
            self.optimizer.pre_update_params()
            for layer in self.layers:
                if hasattr(layer, "weights"):
                    self.optimizer.update_params(layer)
            self.optimizer.post_update_params()

        if plot:
            self._plot_history(loss_history, acc_history, lr_history)

        return loss_history, acc_history

    # ── Predição e avaliação ──────────────────────────────────────────────

    def predict(self, X):
        """
        Faz predições com o modelo treinado (sem Dropout ativo).

        Retorna:
            predictions (np.array): índice da classe prevista por amostra
            probabilities (np.array): probabilidades por classe (saída do Softmax)
        """
        output = self._forward(X, training=False)
        return np.argmax(output, axis=1), output

    def evaluate(self, X, y):
        """Calcula e imprime a acurácia e loss num conjunto de dados."""
        predictions, output = self.predict(X)
        loss = self.loss.calculate(output, y)
        y_labels = y if len(y.shape) == 1 else np.argmax(y, axis=1)
        accuracy = np.mean(predictions == y_labels)
        print(f"Avaliação → acc: {accuracy:.3f} | loss: {loss:.4f}")
        return accuracy, loss

    # ── Salvar e carregar ─────────────────────────────────────────────────

    def save(self, path):
        """Salva o modelo completo (pesos + otimizador) em disco."""
        model_copy = copy.deepcopy(self)
        with open(path, "wb") as f:
            pickle.dump(model_copy, f)
        print(f"✅ Modelo salvo em '{path}'")

    @classmethod
    def load(cls, path):
        """Carrega um modelo salvo e retorna a instância."""
        with open(path, "rb") as f:
            model = pickle.load(f)
        print(f"✅ Modelo carregado de '{path}'")
        return model

    # ── Resumo ────────────────────────────────────────────────────────────

    def summary(self):
        """Imprime um resumo da arquitetura do modelo."""
        print("=" * 55)
        print(f"  {'#':<4} {'Camada':<30} {'Parâmetros'}")
        print("=" * 55)
        total_params = 0
        for i, layer in enumerate(self.layers):
            name = layer.__class__.__name__
            if hasattr(layer, "weights"):
                params = layer.weights.size + layer.biases.size
                total_params += params
                shape = f"{layer.weights.shape[0]} → {layer.weights.shape[1]}"
                print(f"  {i+1:<4} {name:<30} {params:,}  ({shape})")
            else:
                print(f"  {i+1:<4} {name}")
        print("=" * 55)
        print(f"  Total de parâmetros: {total_params:,}")
        print("=" * 55)

    # ── Plot ──────────────────────────────────────────────────────────────

    def _plot_history(self, loss_history, acc_history, lr_history):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        fig.suptitle("Histórico de Treino", fontsize=13, fontweight="bold")

        axes[0].plot(loss_history, color="#e74c3c", linewidth=1.5)
        axes[0].set_title("Loss")
        axes[0].set_xlabel("Época")
        axes[0].set_ylabel("Loss")
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(acc_history, color="#2ecc71", linewidth=1.5)
        axes[1].set_title("Acurácia")
        axes[1].set_xlabel("Época")
        axes[1].set_ylabel("Acurácia")
        axes[1].set_ylim(0, 1.05)
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(lr_history, color="#3498db", linewidth=1.5)
        axes[2].set_title("Learning Rate")
        axes[2].set_xlabel("Época")
        axes[2].set_ylabel("LR")
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()
