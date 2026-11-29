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
    start = (severity - 1) * 10000  # severity 1: 0-9999, 2: 10000-19999, etc.
    end = start + 10000
    return x[start:end], y[start:end]


def make_dataset(x, y, batch_size, shuffle=True):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle:
        ds = ds.shuffle(10000, seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


# ==================== Training with Gradient Clipping ====================
class AdamWithClip(optimizers.Adam):
    def __init__(self, clip_norm=1.0, **kwargs):
        super().__init__(**kwargs)
        self.clip_norm = clip_norm

    def apply_gradients(self, grads_and_vars, **kwargs):
        if self.clip_norm > 0:
            grads, vars_ = zip(*grads_and_vars)
            grads, _ = tf.clip_by_global_norm(grads, self.clip_norm)
            grads_and_vars = zip(grads, vars_)
        return super().apply_gradients(grads_and_vars, **kwargs)


def train_model(model, train_ds, val_ds, optimizer_name, epochs=EPOCHS):
    if optimizer_name == 'adam':
        optimizer = optimizers.Adam(learning_rate=LR)
    elif optimizer_name == 'adam_clip':
        optimizer = AdamWithClip(clip_norm=CLIP_NORM, learning_rate=LR)
    elif optimizer_name == 'grad_clip':
        optimizer = optimizers.Adam(learning_rate=LR, global_clipnorm=CLIP_NORM)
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
        ("Standard + AdamClip", build_standard_net, 'adam_clip'),
        ("NoisyNet + Adam", build_noisynet, 'adam'),
        ("NoisyNet + AdamClip", build_noisynet, 'adam_clip'),
        ("NoisyNet + GradClip", build_noisynet, 'grad_clip'),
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
    
    for base_name in ["Standard + Adam", "NoisyNet + Adam"]:
        base = results[base_name]
        for cmp_name in [n for n in results if n.startswith(base_name.split(" + ")[0]) and n != base_name]:
            diff_clean = results[cmp_name]['clean_test_acc'] - base['clean_test_acc']
            diff_corr = results[cmp_name]['mean_corrupted_acc'] - base['mean_corrupted_acc']
            print(f"{cmp_name} vs {base_name.split(' + ')[1]}: {diff_clean:+.4f} clean, {diff_corr:+.4f} corrupted")
    
    # Save results
    with open(os.path.join(LAB_DIR, 'results_tf_cifarc.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print("\n[OK] Saved results_tf_cifarc.json")
    
    with open(os.path.join(LAB_DIR, 'results_summary_tf_cifarc.md'), 'w') as f:
        f.write("# Lab 3: NoisyNet on CIFAR-10-C (TensorFlow)\n\n")
        f.write(f"**Data**: CIFAR-10 train (40k) / val (10k) / test (10k clean + 15 corruptions × 10k severity 5)\n\n")
        f.write("| Model | Clean Acc | Corrupted Acc | Best Val | Time |\n")
        f.write("|-------|-----------|---------------|----------|------|\n")
        for name, r in results.items():
            f.write(f"| {name} | {r['clean_test_acc']:.4f} | {r['mean_corrupted_acc']:.4f} | {r['best_val_acc']:.4f} | {r['train_time_sec']:.1f}s |\n")
    print("[OK] Saved results_summary_tf_cifarc.md")


if __name__ == "__main__":
    main()