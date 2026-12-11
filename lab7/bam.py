"""Двоскерована асоціативна пам'ять (BAM, Bart Kosko).

Готового пакета з BAM, сумісного з NumPy 2, немає (neurolab і neupy застарілі), тому модель реалізовано тут
окремим модулем на NumPy. Використання:

    from bam import BAM
    bam = BAM(X, Y)                 # X: p x n, Y: p x m, біполярні образи (+1 / -1)
    x, y, steps = bam.run(x0)       # відтворення пари за образом X
    x, y, steps = bam.run_from_y(y0)  # відтворення пари за образом Y
"""
import numpy as np


def sign(net, prev):
    """Порогова функція (5.2): +1, якщо net > 0; -1, якщо net < 0; попередній стан, якщо net = 0."""
    out = np.sign(net)
    out[out == 0] = prev[out == 0]
    return out


class BAM:
    """Шари X і Y зв'язані матрицею ваг W (формула 5.1); активність поширюється X -> Y -> X ... до стійкого стану."""

    def __init__(self, X, Y, rule="kosko"):
        X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
        if rule == "kosko":
            self.Wf = X.T @ Y  # W = sum(X_i^T Y_i), прямий хід X -> Y: net_j = sum_i s_i w_ij
            self.Wb = self.Wf.T  # зворотний хід Y -> X: net_i = sum_j s_j w_ji
        elif rule == "pinv":
            # Проекційна (псевдообернена) BAM: окремі матриці для двох напрямків, кожна відтворює пари точно
            self.Wf = np.linalg.pinv(X) @ Y
            self.Wb = np.linalg.pinv(Y) @ X
        else:
            raise ValueError(f"Невідоме правило навчання: {rule}")

    def forward(self, x, y_prev):
        return sign(np.asarray(x) @ self.Wf, y_prev)

    def backward(self, y, x_prev):
        return sign(np.asarray(y) @ self.Wb, x_prev)

    def run(self, x=None, y=None, max_steps=100):
        """Двостороннє поширення активності до стійкого стану (кроки 1-6 алгоритму BAM)."""
        x = np.ones(self.Wf.shape[0]) if x is None else np.asarray(x, dtype=float).copy()
        y = np.ones(self.Wf.shape[1]) if y is None else np.asarray(y, dtype=float).copy()
        for step in range(1, max_steps + 1):
            y_new = self.forward(x, y)
            x_new = self.backward(y_new, x)
            if np.array_equal(x_new, x) and np.array_equal(y_new, y):
                return x_new, y_new, step
            x, y = x_new, y_new
        return x, y, max_steps

    def run_from_y(self, y, max_steps=100):
        """Те саме, але початкова активність задається на шарі Y (відтворення X за асоційованим образом)."""
        y = np.asarray(y, dtype=float).copy()
        x = self.backward(y, np.ones(self.Wf.shape[0]))
        return self.run(x, y, max_steps)
