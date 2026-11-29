#!/usr/bin/env python3
"""
Lab 2: K-fold CV with Adam vs SAM/ASAM on Wine Quality
Fixed: data leakage, checkpoint restore, fair optimizer comparison, true ASAM
"""
import copy
import hashlib
import json
import time
import random
import requests
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from io import StringIO

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv"
SEED = 42


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


class WineRegressor(nn.Module):
    def __init__(self, input_dim=11, hidden_dims=[64, 32], dropout=0.2):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class SAM(optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, **kwargs):
        defaults = dict(rho=rho, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                e_w = p.grad * scale
                p.add_(e_w)
                self.state[p]["e_w"] = e_w
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.sub_(self.state[p]["e_w"])
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    def _grad_norm(self):
        return torch.norm(torch.stack([
            p.grad.norm(2) for g in self.param_groups for p in g["params"] if p.grad is not None
        ]))

    def step(self, closure=None):
        raise NotImplementedError("SAM requires manual first_step/second_step")

    def zero_grad(self, set_to_none=False):
        self.base_optimizer.zero_grad(set_to_none)


class ASAM(optim.Optimizer):
    """ASAM (Kwon et al., 2021): adaptive sharpness with per-parameter scaling by (|w| + η)"""
    def __init__(self, params, base_optimizer, rho=0.5, eta=0.01, **kwargs):
        defaults = dict(rho=rho, eta=eta, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)

    def _grad_norm(self):
        # ASAM adaptive norm: || g ⊙ (|w| + η) ||
        norms = []
        for group in self.param_groups:
            eta = group["eta"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                weight = p.abs() + eta
                norms.append((weight * p.grad).norm(2))
        return torch.stack(norms).norm(2)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm() + 1e-12
        for group in self.param_groups:
            rho, eta = group["rho"], group["eta"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                weight = (p.abs() + eta) ** 2
                scale = rho * weight / grad_norm
                e_w = p.grad * scale
                p.add_(e_w)
                self.state[p]["e_w"] = e_w
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.sub_(self.state[p]["e_w"])
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    def step(self, closure=None):
        raise NotImplementedError("ASAM requires manual first_step/second_step")

    def zero_grad(self, set_to_none=False):
        self.base_optimizer.zero_grad(set_to_none)


def load_wine_data():
    csv_path = "winequality-white.csv"
    print(f"Загрузка Wine Quality (white) из {csv_path}...")
    try:
        df = pd.read_csv(csv_path, sep=";")
    except FileNotFoundError:
        print("Локальный CSV не найден, загружаю с UCI...")
        resp = requests.get(URL, timeout=30)
        df = pd.read_csv(StringIO(resp.text), sep=";")
    X = df.drop("quality", axis=1).values.astype(np.float32)
    y = df["quality"].values.astype(np.float32)
    return X, y


def train_fold(model, train_loader, val_loader, optimizer_name, rho, epochs=50, lr=1e-3, device="cpu"):
    """Train one fold, return (best_val_loss, best_state_dict)"""
    model.to(device)
    criterion = nn.MSELoss()

    if optimizer_name == "adam":
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        use_sam = False
    elif optimizer_name == "sam":
        optimizer = SAM(model.parameters(), optim.Adam, rho=rho, lr=lr, weight_decay=1e-4)
        use_sam = True
    elif optimizer_name == "asam":
        optimizer = ASAM(model.parameters(), optim.Adam, rho=rho, lr=lr, weight_decay=1e-4)
        use_sam = True
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    best_val_loss = float("inf")
    best_state = None
    patience = 8
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            if use_sam:
                optimizer.zero_grad()
                pred = model(xb)
                loss = criterion(pred, yb)
                loss.backward()
                optimizer.first_step(zero_grad=True)

                pred = model(xb)
                loss = criterion(pred, yb)
                loss.backward()
                optimizer.second_step(zero_grad=True)
            else:
                optimizer.zero_grad()
                pred = model(xb)
                loss = criterion(pred, yb)
                loss.backward()
                optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                val_loss += criterion(pred, yb).item() * xb.size(0)

        val_loss /= len(val_loader.dataset)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    return best_val_loss, best_state


def evaluate_fold(model, test_loader, device="cpu"):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            pred = model(xb).cpu().numpy()
            preds.append(pred)
            targets.append(yb.numpy())
    preds = np.concatenate(preds)
    targets = np.concatenate(targets)
    mse = mean_squared_error(targets, preds)
    r2 = r2_score(targets, preds)
    return mse, r2


def main():
    seed_everything()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"PyTorch: {torch.__version__}")

    X, y = load_wine_data()

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    optimizers = [
        ("adam", None),
        ("sam", 0.05),
        ("sam", 0.1),
        ("asam", 0.5),
        ("asam", 1.0),
    ]

    results = {f"{name}_rho{rho}" if rho else name: {"mse": [], "r2": [], "time": []}
               for name, rho in optimizers}
    per_fold = {k: {"mse": [], "r2": []} for k in results}

    total_start = time.time()

    with open("winequality-white.csv", "rb") as f:
        data_hash = hashlib.sha256(f.read()).hexdigest()

    for fold, (train_idx, test_idx) in enumerate(kf.split(X)):
        fold_start = time.time()
        print(f"\n=== Fold {fold+1}/5 ===")
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        val_size = int(0.2 * len(X_train))
        val_idx = np.random.choice(len(X_train), val_size, replace=False)
        train_mask = np.ones(len(X_train), dtype=bool)
        train_mask[val_idx] = False

        X_train_sub, X_val = X_train[train_mask], X_train[val_idx]
        y_train_sub, y_val = y_train[train_mask], y_train[val_idx]

        scaler = StandardScaler()
        X_train_sub = scaler.fit_transform(X_train_sub)
        X_val = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)

        train_ds = TensorDataset(torch.from_numpy(X_train_sub), torch.from_numpy(y_train[train_mask]))
        val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
        test_ds = TensorDataset(torch.from_numpy(X_test_scaled), torch.from_numpy(y_test))

        for opt_name, rho in optimizers:
            key = f"{opt_name}_rho{rho}" if rho else opt_name
            print(f"  Training {key}...", end=" ", flush=True)
            opt_start = time.time()

            seed = SEED + fold * 1000 + (0 if rho is None else int(rho * 100))
            seed_everything(seed)

            initial_state = WineRegressor().state_dict()
            model = WineRegressor()
            model.load_state_dict(initial_state)

            generator = torch.Generator().manual_seed(seed)
            train_ds = TensorDataset(torch.from_numpy(X_train_sub), torch.from_numpy(y_train[train_mask]))
            val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
            test_ds = TensorDataset(torch.from_numpy(X_test_scaled), torch.from_numpy(y_test))

            train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, pin_memory=True, generator=generator)
            val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, pin_memory=True)
            test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, pin_memory=True)

            best_val, best_state = train_fold(model, train_loader, val_loader, opt_name, rho,
                                              epochs=50, lr=1e-3, device=device)

            model.load_state_dict(best_state)
            mse, r2 = evaluate_fold(model, test_loader, device=device)
            opt_time = time.time() - opt_start

            results[key]["mse"].append(mse)
            results[key]["r2"].append(r2)
            results[key]["time"].append(opt_time)
            per_fold[key]["mse"].append(mse)
            per_fold[key]["r2"].append(r2)

            print(f"MSE={mse:.4f} R2={r2:.4f} ({time.time() - opt_start:.1f}s)")

        print(f"  Fold time: {time.time() - fold_start:.1f}s")

    total_time = time.time() - total_start
    print(f"\n=== ИТОГОВЫЕ РЕЗУЛЬТАТЫ (mean ± std) ===")
    print(f"Total time: {total_time:.1f}s")
    for key in results:
        mse_mean, mse_std = np.mean(results[key]["mse"]), np.std(results[key]["mse"])
        r2_mean, r2_std = np.mean(results[key]["r2"]), np.std(results[key]["r2"])
        t_mean = np.mean(results[key]["time"])
        print(f"{key:15s} MSE: {mse_mean:.4f} ± {mse_std:.4f} | R2: {r2_mean:.4f} ± {r2_std:.4f} | Time: {np.mean(results[key]['time']):.1f}s/fold")

    sam_keys = [k for k in results if k.startswith("sam_")]
    asam_keys = [k for k in results if k.startswith("asam_")]

    if sam_keys:
        best_sam = min(sam_keys, key=lambda k: np.mean(results[k]["mse"]))
        print(f"\nBest SAM: {best_sam} (MSE={np.mean(results[best_sam]['mse']):.4f})")
    if asam_keys:
        best_asam = min(asam_keys, key=lambda k: np.mean(results[k]["mse"]))
        print(f"Best ASAM: {best_asam} (MSE={np.mean(results[best_asam]['mse']):.4f})")

    adam_mse = np.mean(results["adam"]["mse"])
    if sam_keys:
        sam_mse = np.mean(results[best_sam]["mse"])
        print(f"\nSAM vs Adam: {((adam_mse - sam_mse) / adam_mse * 100):+.1f}% MSE change")
    if asam_keys:
        asam_mse = np.mean(results[best_asam]["mse"])
        print(f"ASAM vs Adam: {((adam_mse - asam_mse) / adam_mse * 100):+.1f}% MSE change")

    out = {
        "seed": SEED,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "sklearn_version": __import__("sklearn").__version__,
        "data_hash": data_hash,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "cv_config": {"n_splits": 5, "shuffle": True, "random_state": 42, "val_split_ratio": 0.2},
        "model_config": {"hidden_dims": [64, 32], "dropout": 0.2, "lr": 1e-3, "weight_decay": 1e-4, "epochs": 50, "patience": 8, "batch_size": 64},
        "optimizer_configs": [
            {"name": "adam", "base_optimizer": "Adam"},
            {"name": "sam", "rho": 0.05, "base_optimizer": "Adam"},
            {"name": "sam", "rho": 0.1, "base_optimizer": "Adam"},
            {"name": "asam", "rho": 0.5, "eta": 0.01, "base_optimizer": "Adam"},
            {"name": "asam", "rho": 1.0, "eta": 0.01, "base_optimizer": "Adam"},
        ],
        "results": {k: {"mse_mean": float(np.mean(v["mse"])), "mse_std": float(np.std(v["mse"])),
                        "r2_mean": float(np.mean(v["r2"])), "r2_std": float(np.std(v["r2"])),
                        "time_mean": float(np.mean(v["time"])),
                        "mse_per_fold": [float(x) for x in per_fold[k]["mse"]],
                        "r2_per_fold": [float(x) for x in per_fold[k]["r2"]]}
                   for k, v in results.items()}
    }
    with open("results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\n[OK] Results saved to results.json")


if __name__ == "__main__":
    main()