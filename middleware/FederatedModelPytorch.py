import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms
import numpy as np
from typing import List, Optional

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ===================================================================
#  MODELOS PRIVADO Y COMÚN — PyTorch 
# ===================================================================

class PrivateModel(nn.Module):
    def __init__(self, d_common):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        # Flatten + Fully Connected (fc1, fc2) ; comprimen esas características en un vector de dimensión d_common
        self.fc1 = nn.Linear(32 * 7 * 7, 256) # aplana el tensor, reduce las características a un vector de tamaño 256
        self.fc2 = nn.Linear(256, d_common)

    def forward(self, x):
        x = F.relu(self.conv1(x))      # (B,16,28,28)
        x = self.pool(x)               # (B,16,14,14)
        x = F.relu(self.conv2(x))      # (B,32,14,14)
        x = self.pool(x)               # (B,32,7,7)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))        # vector compartido
        return x


class CommonModel(nn.Module):
    def __init__(self, d_common, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(d_common, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        logits = self.fc2(x)
        return logits


# ===================================================================
#  CLASE FEDERATEDMODEL 
# ===================================================================

class FederatedModel:
    def __init__(self, client_id: str, input_shape=(28, 28, 1),
                 d_common=128, num_classes=10, lr=1e-3):

        self.client_id = client_id
        self.input_shape = input_shape
        self.d_common = d_common
        self.num_classes = num_classes

        # ----- MODELO PRIVADO -----
        # extrae representaciones locales del cliente antes de pasar los datos al modelo común
        self.private_model = PrivateModel(d_common).to(device)

        # ----- MODELO COMÚN -----
        self.common_model = CommonModel(d_common, num_classes).to(device)

        # ----- MODELO COMPLETO (privado + común) -----
        self.full_model = nn.Sequential(self.private_model, self.common_model).to(device)

        # Optimizador y loss
        self.optimizer = optim.Adam(self.full_model.parameters(), lr=lr)
        self.criterion = nn.CrossEntropyLoss()

    # -----------------------------------------------------------
    # Forward privados
    # -----------------------------------------------------------
    def private_forward(self, x):
        self.private_model.eval()
        # (batch, channels, height, width)
        x = torch.tensor(x.transpose(0,3,1,2), dtype=torch.float32).to(device) # reorganiza los ejes del tensor
        with torch.no_grad():
            # Desactiva el cálculo de gradientes
            return self.private_model(x)

    def common_forward(self, shared):
        self.common_model.eval()
        # un tensor shared que viene del modelo privado
        shared = torch.tensor(shared, dtype=torch.float32).to(device)
        with torch.no_grad():
            return self.common_model(shared)

    # -----------------------------------------------------------
    # Entrenamiento local 
    # -----------------------------------------------------------
    def train(self, x, y, epochs=1, batch_size=64, round_num=0):
        self.full_model.train()

        x = torch.tensor(x.transpose(0,3,1,2), dtype=torch.float32)
        y = torch.tensor(y, dtype=torch.long)

        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(x, y),
            batch_size=batch_size,
            shuffle=True
        )

        for ep in range(epochs):
            total_loss = 0
            correct = 0
            total = 0

            for bx, by in loader:
                bx, by = bx.to(device), by.to(device)

                self.optimizer.zero_grad()
                logits = self.full_model(bx)
                loss = self.criterion(logits, by)
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item() * bx.size(0)
                _, pred = torch.max(logits, 1)
                correct += (pred == by).sum().item()
                total += bx.size(0)

        loss = total_loss / total
        acc = correct / total
        print(f"[{self.client_id}] Epoch final: pérdida={loss:.4f}, precisión={acc:.4f}")

    # -----------------------------------------------------------
    # Evaluación 
    # -----------------------------------------------------------
    def evaluate(self, x_test, y_test):
        self.full_model.eval()

        x = torch.tensor(x_test.transpose(0,3,1,2), dtype=torch.float32).to(device)
        y = torch.tensor(y_test, dtype=torch.long).to(device)

        with torch.no_grad():
            logits = self.full_model(x)
            loss = self.criterion(logits, y).item()
            _, pred = torch.max(logits, 1)
            acc = (pred == y).float().mean().item()

        return loss, acc

    # -----------------------------------------------------------
    # Gestión de pesos federados 
    # -----------------------------------------------------------
    def get_common_weights(self) -> List[np.ndarray]:
        return [p.detach().cpu().numpy() for p in self.common_model.parameters()]

    def set_common_weights(self, weights: List[np.ndarray]):
        params = list(self.common_model.parameters())
        for p, w in zip(params, weights):
            p.data = torch.tensor(w, dtype=p.data.dtype, device=device)

    def get_weights(self):
        return self.get_common_weights()

    def set_weights(self, weights):
        self.set_common_weights(weights)

    # -----------------------------------------------------------
    # Carga datos MNIST
    # -----------------------------------------------------------
    def load_data(self, num_samples: int, class_range: Optional[range] = None):
        mnist = datasets.MNIST(
            "./data", train=True, download=True,
            transform=transforms.ToTensor()
        )
        x = mnist.data.numpy().astype(np.float32) / 255.0
        x = x[:, None, :, :]
        y = mnist.targets.numpy()

        if class_range:
            mask = np.isin(y, list(class_range))
            x, y = x[mask], y[mask]

        if len(x) > num_samples:
            idx = np.random.choice(len(x), num_samples, replace=False)
            x, y = x[idx], y[idx]

        return x.transpose(0,2,3,1), y

    def load_test_data(self, class_range: Optional[range] = None):
        mnist = datasets.MNIST(
            "./data", train=False, download=True,
            transform=transforms.ToTensor()
        )
        x = mnist.data.numpy().astype(np.float32) / 255.0
        x = x[:, None, :, :]
        y = mnist.targets.numpy()

        if class_range:
            mask = np.isin(y, list(class_range))
            x, y = x[mask], y[mask]

        return x.transpose(0,2,3,1), y

    # -----------------------------------------------------------
    # Split
    # -----------------------------------------------------------
    def train_val_split(self, x, y, val_ratio=0.2):
        n = len(x)
        idx = np.random.permutation(n)
        val_size = int(n * val_ratio)
        val_idx = idx[:val_size]
        train_idx = idx[val_size:]
        return (x[train_idx], y[train_idx]), (x[val_idx], y[val_idx])

    # -----------------------------------------------------------
    # Evaluación por rangos
    # -----------------------------------------------------------
    def evaluate_on_ranges(self, x_test, y_test, ranges: List[range]):
        results = {}
        for r in ranges:
            mask = np.isin(y_test, list(r))
            xr, yr = x_test[mask], y_test[mask]
            results[f"{r.start}-{r.stop-1}"] = self.evaluate(xr, yr)
        return results
