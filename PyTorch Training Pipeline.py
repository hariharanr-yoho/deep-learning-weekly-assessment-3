import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
torch.manual_seed(42)
np.random.seed(42)
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
print("Device:", device)
data = load_breast_cancer()
X = data.data
y = data.target
print("Features:", X.shape)
print("Classes:", np.unique(y))
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
class CsvDataset(Dataset):

    def __init__(self, X, y):
        self.X = torch.tensor(
            X, dtype=torch.float32
        )

        self.y = torch.tensor(
            y, dtype=torch.float32
        ).reshape(-1, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]
train_dataset = CsvDataset(X_train, y_train)
val_dataset = CsvDataset(X_val, y_val)
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)
val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)
class MLP(nn.Module):

    def __init__(self, input_size):
        super(MLP, self).__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)
model = MLP(X_train.shape[1]).to(device)
total_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)
print("\nParams:", total_params)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)
def evaluate(model, loader):

    model.eval()

    correct = 0
    total = 0
    total_loss = 0

    with torch.no_grad():

        for inputs, targets in loader:

            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)

            loss = criterion(outputs, targets)

            predictions = (
                torch.sigmoid(outputs) >= 0.5
            ).float()

            correct += (
                predictions == targets
            ).sum().item()

            total += targets.size(0)
            total_loss += loss.item() * targets.size(0)

    accuracy = correct / total
    average_loss = total_loss / total

    return accuracy, average_loss
epochs = 40
patience = 7
best_accuracy = 0
best_epoch = 0
best_state = None
wait = 0
train_losses = []
val_accuracies = []
for epoch in range(epochs):

    model.train()

    running_loss = 0

    for inputs, targets in train_loader:

        inputs = inputs.to(device)
        targets = targets.to(device)

        # Zero gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(inputs)

        # Calculate loss
        loss = criterion(outputs, targets)

        # Backpropagation
        loss.backward()

        # Update parameters
        optimizer.step()

        running_loss += loss.item() * targets.size(0)

    train_loss = running_loss / len(train_dataset)

    val_accuracy, val_loss = evaluate(
        model, val_loader
    )

    train_losses.append(train_loss)
    val_accuracies.append(val_accuracy)

    print(
        f"Epoch [{epoch+1}/{epochs}] "
        f"Train Loss: {train_loss:.4f} "
        f"Val Accuracy: {val_accuracy:.4f}"
    )

    # Early stopping based on validation loss
    if best_state is None or val_loss < best_val_loss - 1e-5:

        best_val_loss = val_loss
        best_accuracy = val_accuracy
        best_epoch = epoch + 1

        best_state = copy.deepcopy(model.state_dict())

        wait = 0

    else:
        wait += 1

    if wait >= patience:
        print("Early stopping triggered!")
        break
model.load_state_dict(best_state)
torch.save(
    model.state_dict(),
    "best_model.pth"
)
print("\nBest validation accuracy:",
      round(best_accuracy, 4))
print("Best epoch:", best_epoch)
new_model = MLP(X_train.shape[1]).to(device)
new_model.load_state_dict(
    torch.load(
        "best_model.pth",
        map_location=device,
        weights_only=True
    )
)
new_model.eval()
original_accuracy, _ = evaluate(
    model, val_loader
)
reloaded_accuracy, _ = evaluate(
    new_model, val_loader
)
print("\nOriginal model accuracy:",
      original_accuracy)
print("Reloaded model accuracy:",
      reloaded_accuracy)
print(
    "Identical:",
    np.isclose(
        original_accuracy,
        reloaded_accuracy,
        atol=1e-12
    )
)
logistic_model = LogisticRegression(
    max_iter=2000,
    random_state=42
)
logistic_model.fit(X_train, y_train)
lr_predictions = logistic_model.predict(X_val)
lr_accuracy = accuracy_score(
    y_val, lr_predictions
)
print("\nLogistic Regression Accuracy:",
      round(lr_accuracy, 4))
print("MLP Accuracy:",
      round(reloaded_accuracy, 4))
plt.figure(figsize=(8, 5))
plt.plot(
    range(1, len(train_losses) + 1),
    train_losses,
    label="Training Loss"
)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("PyTorch MLP Training Loss")
plt.legend()
plt.grid(True)
plt.savefig("training_loss.png")
plt.show()
plt.figure(figsize=(8, 5))
plt.plot(
    range(1, len(val_accuracies) + 1),
    val_accuracies,
    color="green",
    label="Validation Accuracy"
)
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Validation Accuracy")
plt.legend()
plt.grid(True)
plt.savefig("validation_accuracy.png")
plt.show()
