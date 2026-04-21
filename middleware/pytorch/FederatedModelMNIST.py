import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import datasets, transforms
import numpy as np
import time

class SimpleNN(nn.Module):
    def __init__(self, input_dim=28*28, hidden_dim=256, num_classes=10):
        super(SimpleNN, self).__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        self.softmax = nn.LogSoftmax(dim=1)  # para clasificación multiclase

    def forward(self, x):
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return self.softmax(x)


class FederatedModel:
    def __init__(self, client_id, device=None):
        self.client_id = client_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SimpleNN().to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.criterion = nn.NLLLoss()
        self.train_loader = None
        self.test_loader = None

    def load_data(self, num_samples=None, class_range=None, batch_size=128):
        """
        Carga MNIST desde torchvision, aplica filtros y prepara DataLoaders.
        """
        transform = transforms.Compose([transforms.ToTensor()])

        # Dataset completo
        train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
        test_dataset  = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

        # Filtrado por clase si procede
        if class_range is not None:
            train_mask = np.isin(train_dataset.targets, class_range)
            test_mask  = np.isin(test_dataset.targets, class_range)
            train_dataset.data = train_dataset.data[train_mask]
            train_dataset.targets = train_dataset.targets[train_mask]
            test_dataset.data = test_dataset.data[test_mask]
            test_dataset.targets = test_dataset.targets[test_mask]

        # Recorte de muestras
        if num_samples:
            train_dataset.data = train_dataset.data[:num_samples]
            train_dataset.targets = train_dataset.targets[:num_samples]

        # DataLoaders
        self.train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        self.test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        return self.train_loader, self.test_loader

    async def train(self, round_num, epochs=1):
        """
        Entrenamiento local del modelo (asincrónico para federated learning).
        """
        self.model.train()
        start = time.time()

        for epoch in range(epochs):
            for batch_idx, (data, target) in enumerate(self.train_loader):
                data, target = data.to(self.device), target.to(self.device)
                self.optimizer.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target)
                loss.backward()
                self.optimizer.step()

        print(f"[Client {self.client_id}] Round {round_num}: {time.time() - start:.2f}s")

    def get_model(self):
        return self.model

    def get_optimizer(self):
        return self.optimizer

    def set_model_and_optimizer(self, model, optimizer):
        self.model = model
        self.optimizer = optimizer

    def get_dataloader(self, batch_size=128):
        return self.train_loader or self.load_data(batch_size=batch_size)[0]

    def get_weights(self):
        return [p.cpu().detach().numpy() for p in self.model.parameters()]

    def set_weights(self, weights):
        with torch.no_grad():
            for param, w in zip(self.model.parameters(), weights):
                param.copy_(torch.tensor(w).to(self.device))

    def evaluate(self):
        """
        Evalúa el modelo en test_loader.
        """
        self.model.eval()
        correct, total, loss_sum = 0, 0, 0.0
        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                loss = self.criterion(output, target)
                loss_sum += loss.item() * data.size(0)
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)

        acc = correct / total
        print(f"[Client {self.client_id}] Evaluation → loss: {loss_sum/total:.4f}, accuracy: {acc:.4f}")
        return loss_sum / total, acc
