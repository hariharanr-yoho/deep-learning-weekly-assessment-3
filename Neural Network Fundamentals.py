
import numpy as np
import matplotlib.pyplot as plt
import torch
def relu(x):
    return np.maximum(0, x)
def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)
def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)
def cross_entropy(y_true, y_pred):
    eps = 1e-12
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(
        y_true * np.log(y_pred) +
        (1 - y_true) * np.log(1 - y_pred)
    )

print("Softmax:", np.round(
    softmax(np.array([2.0, 1.0, 0.1])), 3
))
print("ReLU:", relu(np.array([-2, 0, 3])))
print("Sigmoid:", sigmoid(np.array([0, 1])))
print("MSE:", mse(np.array([1, 0]), np.array([0.8, 0.2])))
print("Cross Entropy:", cross_entropy(
    np.array([1, 0]), np.array([0.8, 0.2])
))
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)
np.random.seed(42)
W1 = np.random.randn(2, 4) * np.sqrt(2 / 2)
b1 = np.zeros((1, 4))
W2 = np.random.randn(4, 1) * np.sqrt(1 / 4)
b2 = np.zeros((1, 1))
def forward(X, W1, b1, W2, b2):
    z1 = np.dot(X, W1) + b1
    a1 = relu(z1)

    z2 = np.dot(a1, W2) + b2
    a2 = sigmoid(z2)

    return z1, a1, a2

def train(learning_rate, epochs=5000):

    global W1, b1, W2, b2

    np.random.seed(42)

    W1 = np.random.randn(2, 4) * np.sqrt(2 / 2)
    b1 = np.zeros((1, 4))
    W2 = np.random.randn(4, 1) * np.sqrt(1 / 4)
    b2 = np.zeros((1, 1))

    losses = []

    for epoch in range(epochs):

        # Forward propagation
        z1, a1, a2 = forward(X, W1, b1, W2, b2)

        loss = cross_entropy(y, a2)
        losses.append(loss)

        # Backpropagation
        dz2 = (a2 - y) / len(X)

        dW2 = np.dot(a1.T, dz2)
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = np.dot(dz2, W2.T)
        dz1 = da1 * (z1 > 0)

        dW1 = np.dot(X.T, dz1)
        db1 = np.sum(dz1, axis=0, keepdims=True)

        # Gradient descent
        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1
        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2

    _, _, predictions = forward(X, W1, b1, W2, b2)

    return predictions.flatten(), losses
predictions, losses = train(learning_rate=0.5)
print("\nXOR Predictions:")
print(np.round(predictions, 2))
print("\nFinal Loss:", losses[-1])
plt.figure(figsize=(8, 5))
plt.plot(losses, color="blue")
plt.title("XOR Neural Network Training Loss")
plt.xlabel("Epochs")
plt.ylabel("Binary Cross Entropy Loss")
plt.grid(True)
plt.savefig("xor_loss.png")
plt.show()
learning_rates = [0.01, 0.5, 5]
plt.figure(figsize=(9, 5))
for lr in learning_rates:
    _, history = train(lr)
    plt.plot(history, label=f"Learning Rate = {lr}")
plt.title("Learning Rate Comparison")
plt.xlabel("Epochs")
plt.ylabel("Binary Cross Entropy Loss")
plt.legend()
plt.grid(True)
plt.savefig("learning_rate_comparison.png")
plt.show()

# f = (w*x + b - t)^2
# w=1, x=2, b=0, t=10
w = 1
x = 2
b = 0
t = 10
error = w * x + b - t
dw = 2 * error * x
db = 2 * error
print("\nManual Gradients:")
print("dw =", dw)
print("db =", db)
w_t = torch.tensor(1.0, requires_grad=True)
b_t = torch.tensor(0.0, requires_grad=True)
x_t = torch.tensor(2.0)
t_t = torch.tensor(10.0)
loss = (w_t * x_t + b_t - t_t) ** 2
loss.backward()
print("\nPyTorch Autograd:")
print("w.grad =", w_t.grad.item())
print("b.grad =", b_t.grad.item())
