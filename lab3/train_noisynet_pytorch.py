#!/usr/bin/env python3
"""
Lab 3: NoisyNet on CIFAR-10-C (PyTorch implementation)
Runs on CUDA, much faster
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Dataset
from torchvision import transforms
import json
import time
import pickle

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
CIFAR_ROOT = os.path.join(LAB_DIR, "torch_data", "cifar-10-batches-py")

# ==================== NoisyLinear Layer ====================

class NoisyLinear(nn.Module):
    """
    NoisyNet layer: adds parametric noise to weights and biases.
    From "Noisy Networks for Exploration" (Fortunato et al., 2018)
    """
    def __init__(self, in_features, out_features, sigma_init=0.017):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.sigma_init = sigma_init

        # Weight parameters: mu and sigma
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.register_buffer('weight_epsilon', torch.empty(out_features, in_features))

        # Bias parameters: mu and sigma
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        self.register_buffer('bias_epsilon', torch.empty(out_features))

        self.reset_parameters()

    def reset_parameters(self):
        mu_range = 1 / np.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.sigma_init / np.sqrt(self.in_features))
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.sigma_init / np.sqrt(self.out_features))

    def _factorized_noise(self, size):
        noise = torch.randn(size, device=self.weight_mu.device)
        return noise.sign() * noise.abs().sqrt()

    def forward(self, x):
        if self.training:
            weight_eps = self._factorized_noise(self.weight_mu.size())
            bias_eps = self._factorized_noise(self.bias_mu.size())
            self.weight_epsilon.copy_(weight_eps)
            self.bias_epsilon.copy_(bias_eps)
            weight = self.weight_mu + self.weight_sigma * weight_eps
            bias = self.bias_mu + self.bias_sigma * bias_eps
        else:
            weight = self.weight_mu
            bias = self.bias_mu
        return nn.functional.linear(x, weight, bias)


# ==================== AdamClip Optimizer ====================

class AdamClip(optim.Adam):
    def __init__(self, params, clip_norm=1.0, **kwargs):
        super().__init__(params, **kwargs)
        self.clip_norm = clip_norm

    @torch.no_grad()
    def step(self, closure=None):
        if self.clip_norm > 0:
            for group in self.param_groups:
                params = [p for p in group['params'] if p.grad is not None]
                if params:
                    torch.nn.utils.clip_grad_norm_(params, self.clip_norm)
        return super().step(closure)


# ==================== Models ====================

class CNNBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 128), nn.ReLU(),
            nn.Dropout(0.5)
        )

    def forward(self, x):
        return self.features(x)


class StandardNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.backbone = CNNBackbone()
        self.head = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.backbone(x)
        return self.head(x)


class NoisyNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.backbone = CNNBackbone()
        self.head = nn.Sequential(
            NoisyLinear(128, 128), nn.ReLU(), nn.Dropout(0.5),
            NoisyLinear(128, num_classes)
        )

    def forward(self, x):
        x = self.backbone(x)
        return self.head(x)


# ==================== Data ====================

def load_cifar10_local(root):
    """Load CIFAR-10 from already extracted batches"""
    def load_batch(filepath):
        with open(filepath, 'rb') as f:
            data = pickle.load(f, encoding='bytes')
        images = data[b'data'].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
        labels = np.array(data[b'labels'], dtype=np.int64)
        return images, labels

    # Train batches
    train_images, train_labels = [], []
    for i in range(1, 6):
        imgs, lbls = load_batch(os.path.join(root, f'data_batch_{i}'))
        train_images.append(imgs)
        train_labels.append(lbls)
    train_images = np.concatenate(train_images, axis=0)
    train_labels = np.concatenate(train_labels, axis=0)

    # Test batch
    test_images, test_labels = load_batch(os.path.join(root, 'test_batch'))

    return train_images, train_labels, test_images, test_labels


class CIFAR10LocalDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]  # (3, 32, 32) float32 [0,1]
        label = self.labels[idx]
        if self.transform:
            # Convert to PIL for transforms
            img = torch.from_numpy(img)
            img = transforms.ToPILImage()(img)
            img = self.transform(img)
        else:
            img = torch.from_numpy(img)
        return img, label


def get_dataloaders(batch_size=128):
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
    ])
    transform_test = transforms.Compose([transforms.ToTensor()])

    if not os.path.exists(os.path.join(CIFAR_ROOT, 'data_batch_1')):
        from torchvision import datasets
        datasets.CIFAR10(root=os.path.join(LAB_DIR, 'torch_data'), train=True, download=True)
        datasets.CIFAR10(root=os.path.join(LAB_DIR, 'torch_data'), train=False, download=True)

    train_images, train_labels, test_images, test_labels = load_cifar10_local(CIFAR_ROOT)

    train_dataset = CIFAR10LocalDataset(train_images, train_labels, transform_train)
    test_dataset = CIFAR10LocalDataset(test_images, test_labels, transform_test)

    # Split train into train/val
    val_size = 5000
    train_size = len(train_dataset) - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(train_dataset, [train_size, val_size])

    # Add noise to test set (simulating CIFAR-10-C gaussian_noise severity 3)
    class NoisyDataset(Dataset):
        def __init__(self, dataset, noise_std=0.2):
            self.dataset = dataset
            self.noise_std = noise_std

        def __len__(self):
            return len(self.dataset)

        def __getitem__(self, idx):
            img, label = self.dataset[idx]
            noise = torch.randn_like(img) * self.noise_std
            return torch.clamp(img + noise, 0, 1), label

    test_dataset = NoisyDataset(test_dataset, noise_std=0.2)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    return train_loader, val_loader, test_loader


# ==================== Training ====================

def train_model(model, train_loader, val_loader, optimizer_name, epochs=10, lr=1e-3, clip=0):
    model.to(device)
    criterion = nn.CrossEntropyLoss()

    if optimizer_name == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    elif optimizer_name == 'adam_clip':
        optimizer = AdamClip(model.parameters(), lr=lr, weight_decay=1e-4, clip_norm=clip)
    elif optimizer_name == 'adam_gradclip':
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)
    scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None

    best_val_acc = 0
    patience = 5
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad()
            if scaler:
                with torch.amp.autocast('cuda'):
                    pred = model(xb)
                    loss = criterion(pred, yb)
                scaler.scale(loss).backward()
                if optimizer_name == 'adam_gradclip':
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                pred = model(xb)
                loss = criterion(pred, yb)
                loss.backward()
                if optimizer_name == 'adam_gradclip':
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()

            train_loss += loss.item()

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                if scaler:
                    with torch.amp.autocast('cuda'):
                        pred = model(xb)
                        val_loss += criterion(pred, yb).item()
                else:
                    pred = model(xb)
                    val_loss += criterion(pred, yb).item()
                val_correct += (pred.argmax(1) == yb).sum().item()
                val_total += yb.size(0)

        val_acc = val_correct / val_total
        val_loss /= len(val_loader)
        scheduler.step(val_loss)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    return best_val_acc


def evaluate_model(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            correct += (pred.argmax(1) == yb).sum().item()
            total += yb.size(0)
    return correct / total


# ==================== Main ====================

def main():
    print("=" * 55)
    print("Lab 3: NoisyNet on CIFAR-10-C (PyTorch)")
    print("=" * 55)

    train_loader, val_loader, test_loader = get_dataloaders(128)
    print(f"Data loaded: train={len(train_loader.dataset)}, val={len(val_loader.dataset)}, test={len(test_loader.dataset)}")

    experiments = [
        ("Standard + Adam", StandardNet, 'adam', 0),
        ("NoisyNet + Adam", NoisyNet, 'adam', 0),
        ("NoisyNet + GradClip", NoisyNet, 'adam_gradclip', 1.0),
        ("NoisyNet + AdamClip", NoisyNet, 'adam_clip', 1.0),
    ]

    results = {}
    for name, model_class, opt_name, clip in experiments:
        print(f"\nTraining: {name}...", end=" ", flush=True)
        start = time.time()
        model = model_class()
        best_val = train_model(model, train_loader, val_loader, opt_name, epochs=15, clip=clip)
        test_acc = evaluate_model(model, test_loader)
        elapsed = time.time() - start
        results[name] = {'test_acc': test_acc, 'best_val_acc': best_val, 'time': elapsed}
        print(f"Test Acc={test_acc:.4f} Best Val={best_val:.4f} ({elapsed:.1f}s)")

    print("\n" + "=" * 55)
    print("RESULTS")
    print("=" * 55)
    print(f"{'Model':<25} {'Test Acc':>9} {'Best Val':>9} {'Time':>5}")
    print("-" * 55)
    for name, r in results.items():
        print(f"{name:<25} {r['test_acc']:>9.4f} {r['best_val_acc']:>9.4f} {r['time']:>4.1f}s")

    std = results["Standard + Adam"]['test_acc']
    noisy = results["NoisyNet + Adam"]['test_acc']
    print(f"\nNoisyNet vs Standard (Adam): {noisy - std:+.4f}")

    base = results["NoisyNet + Adam"]['test_acc']
    for k in ["NoisyNet + GradClip", "NoisyNet + AdamClip"]:
        print(f"{k} vs Adam: {results[k]['test_acc'] - base:+.4f}")

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print("\n[OK] Saved results.json")


if __name__ == "__main__":
    main()