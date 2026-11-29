#!/usr/bin/env python3
"""
Lab 3: NoisyNet on CIFAR-10-C (TensorFlow + Real Data)
True NoisyNet with factorized noise, proper optimizer configs, correct CIFAR-10-C slicing
"""
import os
import json
import time
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, optimizers, callbacks
from keras import ops

# Reproducibility
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Paths
LAB_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(LAB_DIR, "CIFAR-10-C")
CLEAN_TRAIN_SIZE = 40000
VAL_SIZE = 10000
TEST_SIZE = 10000
BATCH_SIZE = 32
EPOCHS = 15
LR = 1e-3
CLIP_NORM = 1.0

# ==================== True NoisyNet Layer (Factorized Noise) ====================
class NoisyDense(layers.Layer):
    """True NoisyNet layer with factorized Gaussian noise (Fortunato et al., 2018)"""
    def __init__(self, units, sigma_init=0.5, activation=None, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.sigma_init = sigma_init
        self.activation = keras.activations.get(activation)

    def build(self, input_shape):
        in_features = int(input_shape[-1])
        out_features = self.units
        
        # mu and sigma for weights
        mu_range = 1 / np.sqrt(in_features)
        self.w_mu = self.add_weight(
            name='w_mu', shape=(in_features, self.units),
            initializer=keras.initializers.RandomUniform(-mu_range, mu_range),
            trainable=True
        )
        self.w_sigma = self.add_weight(
            name='w_sigma', shape=(in_features, self.units),
            initializer=keras.initializers.Constant(self.sigma_init / np.sqrt(in_features)),
            trainable=True
        )
        
        # mu and sigma for biases
        self.b_mu = self.add_weight(
            name='b_mu', shape=(self.units,),
            initializer=keras.initializers.RandomUniform(-mu_range, mu_range),
            trainable=True
        )
        self.b_sigma = self.add_weight(
            name='b_sigma', shape=(self.units,),
            initializer=keras.initializers.Constant(self.sigma_init / np.sqrt(in_features)),
            trainable=True
        )
        
        self.activation_fn = keras.activations.get(self.activation)
        super().build(input_shape)

    def call(self, inputs, training=None):
        in_features = tf.shape(inputs)[-1]
        
        # Factorized noise: eps_in (in_features), eps_out (units)
        eps_in = tf.random.normal([in_features])
        eps_out = tf.random.normal([self.units])
        
        # Factorized noise: sign * sqrt(|eps|)
        def f(x):
            return tf.sign(x) * tf.sqrt(tf.abs(x) + 1e-9)
        
        eps_in = f(eps_in)
        eps_out = f(eps_out)
        
        # Outer product for weight noise: (in_features, units)
        eps_w = tf.einsum('i,j->ij', eps_in, eps_out)
        eps_b = eps_out
        
        if training:
            w = self.w_mu + self.w_sigma * eps_w
            b = self.b_mu + self.b_sigma * eps_b
        else:
            w = self.w_mu
            b = self.b_mu
        
        x = tf.matmul(inputs, w) + b
        if self.activation_fn is not None:
            x = self.activation_fn(x)
        return x


# ==================== Models ====================
def build_cnn_backbone():
    return keras.Sequential([
        layers.Input(shape=(32, 32, 3)),
        layers.Conv2D(16, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(2),
        layers.Conv2D(32, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
    ], name="cnn_backbone")

def build_standard_net(num_classes=10):
    backbone = build_cnn_backbone()
    head = keras.Sequential([
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes),
    ], name="standard_head")
    inputs = keras.Input(shape=(32, 32, 3))
    x = backbone(inputs)
    outputs = head(x)
    return keras.Model(inputs, outputs, name="StandardNet")

def build_noisynet(num_classes=10):
    backbone = build_cnn_backbone()
    head = keras.Sequential([
        NoisyDense(128, activation='relu'),
        layers.Dropout(0.5),
        NoisyDense(num_classes),
    ], name="noisynet_head")
    inputs = keras.Input(shape=(32, 32, 3))
    x = backbone(inputs)
    outputs = head(x)
    return keras.Model(inputs, outputs, name="NoisyNet")


# ==================== Data Loading ====================
def load_cifar10_clean():
    import torch
    import torchvision
    import torchvision.transforms as transforms
    
    print("  Loading CIFAR-10 via torchvision...")
    transform = transforms.Compose([transforms.ToTensor()])
    
    train_dataset = torchvision.datasets.CIFAR10(
        root=os.path.join(LAB_DIR, 'torch_data'), train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=os.path.join(LAB_DIR, 'torch_data'), train=False, download=True, transform=transform
    )
    
    x_train = np.stack([train_dataset[i][0].numpy() for i in range(len(train_dataset))], axis=0)
    y_train = np.array([train_dataset[i][1] for i in range(len(train_dataset))], dtype='int32')
    x_test = np.stack([test_dataset[i][0].numpy() for i in range(len(test_dataset))], axis=0)
    y_test = np.array([test_dataset[i][1] for i in range(len(test_dataset))], dtype='int32')
    
    x_train = np.transpose(x_train, (0, 2, 3, 1))
    x_test = np.transpose(x_test, (0, 2, 3, 1))
    
    x_val = x_train[CLEAN_TRAIN_SIZE:CLEAN_TRAIN_SIZE+VAL_SIZE]
    y_val = y_train[CLEAN_TRAIN_SIZE:CLEAN_TRAIN_SIZE+VAL_SIZE]
    x_train = x_train[:CLEAN_TRAIN_SIZE]
    y_train = y_train[:CLEAN_TRAIN_SIZE]
    
    print(f"  Loaded: train={len(x_train)}, val={len(x_val)}, test={len(x_test)}")
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def load_cifarc_corruption(corruption_name, severity=5):
    path = os.path.join(DATA_DIR, f"{corruption_name}.npy")
    labels_path = os.path.join(DATA_DIR, "labels.npy")
    
    x = np.load(path).astype('float32') / 255.0
    y = np.load(labels_path).astype('int32')
    
    # CIFAR-10-C: 50000 images = 10k per corruption × 5 severities = 2000 per severity
    # Layout: 10k per corruption, 2000 per severity, 5 severities
    start = (severity - 1) * 2000  # severity 1: 0-1999, 2: 2000-3999, ..., 5: 8000-9999
    end = start + 2000
    return x[start:end], y[start:end]


def make_dataset(x, y, batch_size, shuffle=True):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle:
        ds = ds.shuffle(10000, seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


class AdamClip(keras.optimizers.Optimizer):
    """Adam with adaptive per-coordinate gradient clipping (AdamClip / AdamWClip).
    Clipping threshold per coordinate = clip_k * sqrt(v_hat_{t-1}) + clip_min
    where v_hat_{t-1} = v_{t-1} / (1 - beta2^{t-1}) is the bias-corrected 2nd moment
    from the PREVIOUS step (before current gradient update)."""
    def __init__(self, learning_rate=1e-3, beta_1=0.9, beta_2=0.999, epsilon=1e-8,
                 clip_k=3.0, clip_min=1e-10, warmup_steps=10, name="AdamClip", **kwargs):
        super().__init__(learning_rate=learning_rate, name=name, **kwargs)
        self.beta_1 = beta_1
        self.beta_2 = beta_2
        self.epsilon = epsilon
        self.clip_k = clip_k
        self.clip_min = clip_min
        self.warmup_steps = warmup_steps

    def build(self, var_list):
        if self.built:
            return
        super().build(var_list)
        self._m = [self.add_variable_from_reference(v, "m") for v in var_list]
        self._v = [self.add_variable_from_reference(v, "v") for v in var_list]
        # Counters for logging: how many gradient coordinates were clipped
        self.n_clipped = self.add_variable(shape=(), initializer="zeros", name="n_clipped")
        self.n_total = self.add_variable(shape=(), initializer="zeros", name="n_total")

    def update_step(self, gradient, variable, learning_rate):
        lr = ops.cast(learning_rate, variable.dtype)
        g = ops.cast(gradient, variable.dtype)
        t = ops.cast(self.iterations + 1, variable.dtype)
        i = self._get_variable_index(variable)
        m, v = self._m[i], self._v[i]
        b1 = ops.cast(self.beta_1, variable.dtype)
        b2 = ops.cast(self.beta_2, variable.dtype)

        # Threshold uses v_hat_{t-1} = v / (1 - beta2^{t-1})
        bc_prev = 1.0 / (1.0 - ops.power(b2, ops.maximum(t - 1.0, 1.0)))
        thr = ops.maximum(self.clip_k * ops.sqrt(v * bc_prev), self.clip_min)

        # Apply clipping only after warmup
        active = ops.cast(t > self.warmup_steps, variable.dtype)
        g_clip = ops.clip(g, -thr, thr)

        # Update counters
        self.n_clipped.assign_add(active * ops.sum(ops.cast(ops.abs(g) > thr, "float32")))
        self.n_total.assign_add(active * ops.cast(ops.size(g), "float32"))

        # Use clipped gradient after warmup
        g = active * g_clip + (1.0 - active) * g

        # Standard Adam updates
        self.assign(m, b1 * m + (1.0 - b1) * g)
        self.assign(v, b2 * v + (1.0 - b2) * ops.square(g))
        m_hat = m / (1.0 - ops.power(b1, t))
        v_hat = v / (1.0 - ops.power(b2, t))
        self.assign_sub(variable, lr * m_hat / (ops.sqrt(v_hat) + self.epsilon))

    def get_config(self):
        return {**super().get_config(),
                "beta_1": self.beta_1, "beta_2": self.beta_2, "epsilon": self.epsilon,
                "clip_k": self.clip_k, "clip_min": self.clip_min, "warmup_steps": self.warmup_steps}


def train_model(model, train_ds, val_ds, optimizer_name, epochs=EPOCHS):
    if optimizer_name == 'adam':
        optimizer = optimizers.Adam(learning_rate=LR)
    elif optimizer_name == 'adam_clipnorm':
        # Standard global gradient norm clipping
        optimizer = optimizers.Adam(learning_rate=LR, global_clipnorm=CLIP_NORM)
    elif optimizer_name == 'adamclip':
        # True adaptive per-coordinate clipping (AdamClip / AdamWClip)
        optimizer = AdamClip(learning_rate=LR, clip_k=3.0, clip_min=1e-10, warmup_steps=10)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    model.compile(
        optimizer=optimizer,
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy']
    )
    
    early_stop = callbacks.EarlyStopping(
        monitor='val_accuracy', patience=5, restore_best_weights=True, mode='max', verbose=1
    )
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor='val_accuracy', factor=0.5, patience=3, mode='max', verbose=1
    )
    
    start = time.time()
    history = model.fit(
        train_ds, validation_data=val_ds,
        epochs=epochs, callbacks=[early_stop, reduce_lr], verbose=1
    )
    elapsed = time.time() - start
    
    return history.history, elapsed


def evaluate_model(model, test_ds):
    loss, acc = model.evaluate(test_ds, verbose=0)
    return float(acc), float(loss)


# ==================== Main ====================
def main():
    SEED = 42
    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    
    print("=" * 60)
    print("Lab 3: NoisyNet on CIFAR-10-C (TensorFlow + Real Data)")
    print("=" * 60)
    
    # Load clean CIFAR-10 for training
    print("\n[1/4] Loading clean CIFAR-10...")
    (x_train, y_train), (x_val, y_val), (x_test_clean, y_test_clean) = load_cifar10_clean()
    train_ds = make_dataset(x_train, y_train, BATCH_SIZE, shuffle=True)
    val_ds = make_dataset(x_val, y_val, BATCH_SIZE, shuffle=False)
    test_clean_ds = make_dataset(x_test_clean, y_test_clean, BATCH_SIZE, shuffle=False)
    print(f"  Train: {len(x_train)}, Val: {len(x_val)}, Test(clean): {len(x_test_clean)}")
    
    # Load CIFAR-10-C corruptions for testing (severity 5)
    print("\n[2/4] Loading CIFAR-10-C corruptions (severity 5)...")
    corruptions = [
        'gaussian_noise', 'shot_noise', 'impulse_noise',
        'defocus_blur', 'gaussian_blur', 'motion_blur', 'zoom_blur',
        'snow', 'frost', 'fog', 'brightness', 'contrast',
        'elastic_transform', 'pixelate', 'jpeg_compression'
    ]
    test_corrupted = {}
    for c in corruptions:
        x_c, y_c = load_cifarc_corruption(c, severity=5)
        test_corrupted[c] = make_dataset(x_c, y_c, BATCH_SIZE, shuffle=False)
    print(f"  Loaded {len(corruptions)} corruption types")
    
    # Experiments - now includes NoisyNet + GradClip
    experiments = [
        ("Standard + Adam", build_standard_net, 'adam'),
        ("Standard + AdamClip", build_standard_net, 'adamclip'),
        ("NoisyNet + Adam", build_noisynet, 'adam'),
        ("NoisyNet + Adam (clipnorm)", build_noisynet, 'adam_clipnorm'),
        ("NoisyNet + AdamClip", build_noisynet, 'adamclip'),
    ]
    
    results = {}
    
    for name, builder, opt_name in experiments:
        print(f"\n[3/5] Training: {name}...")
        keras.utils.set_random_seed(SEED)
        model = builder()
        
        history, elapsed = train_model(model, train_ds, val_ds, opt_name)
        
        # Evaluate on clean test
        clean_acc, clean_loss = evaluate_model(model, test_clean_ds)
        
        # Evaluate on corruptions (mean across all)
        corr_accs = []
        for c_name, c_ds in test_corrupted.items():
            acc, _ = evaluate_model(model, c_ds)
            corr_accs.append(acc)
        mean_corr_acc = np.mean(corr_accs)
        
        best_val_acc = max(history['val_accuracy'])
        
        results[name] = {
            'clean_test_acc': clean_acc,
            'mean_corrupted_acc': float(mean_corr_acc),
            'best_val_acc': float(best_val_acc),
            'train_time_sec': elapsed,
            'epochs_run': len(history['loss']),
        }
        print(f"  Clean Test Acc: {clean_acc:.4f} | Mean Corrupted Acc: {mean_corr_acc:.4f} | Time: {elapsed:.1f}s")
    
    # Summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"{'Model':<25} {'Clean Acc':>10} {'Corrupt Acc':>12} {'Best Val':>10} {'Time':>6}")
    print("-" * 60)
    for name, r in results.items():
        print(f"{name:<25} {r['clean_test_acc']:>10.4f} {r['mean_corrupted_acc']:>12.4f} {r['best_val_acc']:>10.4f} {r['train_time_sec']:>5.1f}s")
    
    # Comparisons
    std_adam = results["Standard + Adam"]['clean_test_acc']
    noisy_adam = results["NoisyNet + Adam"]['clean_test_acc']
    print(f"\nNoisyNet vs Standard (Adam): {noisy_adam - std_adam:+.4f} clean, "
          f"{results['NoisyNet + Adam']['mean_corrupted_acc'] - results['Standard + Adam']['mean_corrupted_acc']:+.4f} corrupted")
    
    # Compare AdamClip vs Adam (global clipnorm) for NoisyNet
    print(f"\nNoisyNet + AdamClip vs Adam (clipnorm): "
          f"{results['NoisyNet + AdamClip']['clean_test_acc'] - results['NoisyNet + Adam (clipnorm)']['clean_test_acc']:+.4f} clean, "
          f"{results['NoisyNet + AdamClip']['mean_corrupted_acc'] - results['NoisyNet + Adam (clipnorm)']['mean_corrupted_acc']:+.4f} corrupted")
    
    print(f"\nStandard + AdamClip vs Adam: "
          f"{results['Standard + AdamClip']['clean_test_acc'] - results['Standard + Adam']['clean_test_acc']:+.4f} clean, "
          f"{results['Standard + AdamClip']['mean_corrupted_acc'] - results['Standard + Adam']['mean_corrupted_acc']:+.4f} corrupted")
    
    # Save results
    with open(os.path.join(LAB_DIR, 'results_tf_cifarc.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print("\n[OK] Saved results_tf_cifarc.json")
    
    with open(os.path.join(LAB_DIR, 'results_summary_tf_cifarc.md'), 'w') as f:
        f.write("# Lab 3: NoisyNet on CIFAR-10-C (TensorFlow)\n\n")
        f.write(f"**Data**: CIFAR-10 train (40k) / val (10k) / test (10k clean + 15 corruptions x 10k severity 5)\n\n")
        f.write("| Model | Clean Acc | Corrupted Acc | Best Val | Time |\n")
        f.write("|-------|-----------|---------------|----------|------|\n")
        for name, r in results.items():
            f.write(f"| {name} | {r['clean_test_acc']:.4f} | {r['mean_corrupted_acc']:.4f} | {r['best_val_acc']:.4f} | {r['train_time_sec']:.1f}s |\n")
    print("[OK] Saved results_summary_tf_cifarc.md")


if __name__ == "__main__":
    main()