import numpy as np


def softmax(batch):
    Y = np.zeros(batch.shape)
    for i in range(len(batch)):
        puteri = np.exp(batch[i])
        Y[i] = puteri / puteri.sum()
    return Y


def target_10clase(vect):
    T = np.zeros((len(vect), 10))
    for i in range(len(vect)):
        T[i][vect[i]] = 1
    return T


class MLP:
    def __init__(self, n_input=784, n_hidden=100, n_output=10, lam=0.0005):
        self.n_input = n_input
        self.n_hidden = n_hidden
        self.n_output = n_output
        self.lam = lam

        # Initialize weights and biases
        self.W1 = np.random.randn(self.n_input, self.n_hidden) * 0.1
        self.b1 = np.zeros((1, self.n_hidden))
        self.W2 = np.random.randn(self.n_hidden, self.n_output) * 0.1
        self.b2 = np.zeros((1, self.n_output))

    def forward(self, batch_input):
        Z1 = batch_input @ self.W1 + self.b1
        A1 = np.maximum(0, Z1)  # relu
        Z2 = A1 @ self.W2 + self.b2
        Y = softmax(Z2)
        return A1, Y

    def backward(self, batch_input, Tb, A1, Y, w2, lam, w1):
        E2 = (
            Tb - Y
        )  # calculez eroarea de la A2 <-> neuronii de output <-este derivata de la w1 practic
        E1 = (E2 @ w2.T) * (
            A1 > 0
        )  # in loc sa fac panta sigmoid->fac panta relu: 1 activ, 0 altceva

        dw2 = A1.T @ E2 / len(batch_input) - lam * w2  # w2 corectate + L2
        db2 = E2.mean(axis=0)  # biasuri2 corectate

        dw1 = batch_input.T @ E1 / len(batch_input) - lam * w1
        db1 = E1.mean(axis=0)

        return dw1, db1, dw2, db2

    def update(self, dw1, db1, dw2, db2, lr):
        self.W1 = self.W1 + lr * dw1
        self.b1 = self.b1 + lr * db1
        self.W2 = self.W2 + lr * dw2
        self.b2 = self.b2 + lr * db2

    def train(self, batch_input, batch_target, lr):
        A1, Y = self.forward(batch_input)
        dw1, db1, dw2, db2 = self.backward(
            batch_input, batch_target, A1, Y, self.W2, self.lam, self.W1
        )
        self.update(dw1, db1, dw2, db2, lr)

    def predict(self, batch_input):
        _, Y = self.forward(batch_input)
        return np.argmax(Y, axis=1)

    def predict_proba(self, batch_input):
        _, Y = self.forward(batch_input)
        return Y

    def save(self, cale):
        np.savez(cale, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    def load(self, cale):
        date = np.load(cale)
        self.W1 = date["W1"]
        self.b1 = date["b1"]
        self.W2 = date["W2"]
        self.b2 = date["b2"]
