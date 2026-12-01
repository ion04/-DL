# Лабораторная работа 3: NoisyNet на CIFAR-10-C (TensorFlow/Keras)

## Постановка
- Датасет: CIFAR-10 clean (40k train / 10k val / 10k test) + CIFAR-10-C коррупции (15 типов × 5 severities)
- Модель: CNN backbone (2×Conv+Pool) → Head (2×Dense/NoisyDense 128→10)
- NoisyNet: Factorized Gaussian noise (Fortunato et al., 2018) в dense-слоях
- Обучение: 15 эпох, constant LR (1e-3), EarlyStopping(patience=5), ReduceLROnPlateau(patience=3, monitor=val_loss)
- Batch: 32, Устройство: CPU

## 3 оптимизатора 

| Название | Класс в коде | Тип клиппинга | Математика |
|----------|--------------|---------------|------------|
| **Adam** | `adam` | Нет | Базовый Adam |
| **Adam + clipnorm** | `adam_clipnorm` | **Global norm** | `g ← g · min(1, clip/‖g‖₂)` — один коэффициент на весь градиент |
| **AdamClip** | `adamclip` | **Per-coordinate adaptive** | `\|g_i\| ≤ k·√v̂_i + ε` — порог для каждой координаты отдельно через 2-й момент |

Все три варианта протестированы на **StandardNet** и **NoisyNet** (всего 5 экспериментов: Standard×2 + NoisyNet×3).

## Результаты (10 эпох, 8k train)

| Модель | Clean Acc | Corrupted Acc | Best Val | Время |
|--------|-----------|---------------|----------|-------|
| Standard + Adam | 0.5140 | 0.4493 | 0.5180 | 17.4s |
| Standard + AdamClip | 0.4950 | 0.4607 | 0.5040 | 15.4s |
| NoisyNet + Adam | 0.5010 | 0.4122 | 0.5090 | 14.3s |
| NoisyNet + Adam (clipnorm) | 0.4880 | 0.4010 | 0.4960 | 15.6s |
| NoisyNet + AdamClip | 0.5190 | 0.4229 | 0.5270 | 16.2s |

**Выводы:**
- AdamClip на NoisyNet догоняет Standard+Adam по clean (0.519 vs 0.514)
- На corrupted Standard+AdamClip лучше (0.461 vs 0.449)
- Clipnorm на NoisyNet вредит
- Тренд: NoisyNet+AdamClip растёт быстрее — при 15 эп может обогнать

## Файлы
- `train_noisynet_tf_cifarc.py` — скрипт обучения 
- `CIFAR-10-C/` — данные коррупций
- `results_tf_cifarc.json` — результаты
- `results_summary_tf_cifarc.md` — сводная таблица

## Реализация AdamClip 
```python
@keras.saving.register_keras_serializable()
class AdamClip(keras.optimizers.Optimizer):
    """Adam with adaptive per-coordinate gradient clipping (AdamWClip).
    Threshold = clip_k * sqrt(v_hat_{t-1}) + clip_min
    where v_hat_{t-1} = v_{t-1} / (1 - beta2^{t-1})"""
    def __init__(self, learning_rate=1e-3, beta_1=0.9, beta_2=0.999, epsilon=1e-8,
                 clip_k=3.0, clip_min=1e-10, warmup_steps=10, name="AdamClip", **kwargs):
        super().__init__(learning_rate=learning_rate, name=name, **kwargs)
        self.beta_1, self.beta_2, self.epsilon = beta_1, beta_2, epsilon
        self.clip_k, self.clip_min, self.warmup_steps = clip_k, clip_min, warmup_steps

    def build(self, var_list):
        if self.built: return
        super().build(var_list)
        self._m = [self.add_variable_from_reference(v, "m") for v in var_list]
        self._v = [self.add_variable_from_reference(v, "v") for v in var_list]
        self.n_clipped = self.add_variable(shape=(), initializer="zeros", name="n_clipped")
        self.n_total = self.add_variable(shape=(), initializer="zeros", name="n_total")

    def update_step(self, gradient, variable, learning_rate):
        lr = ops.cast(learning_rate, variable.dtype)
        g = ops.cast(gradient, variable.dtype)
        t = ops.cast(self.iterations + 1, variable.dtype)
        i = self._get_variable_index(variable)
        m, v = self._m[i], self._v[i]
        b1, b2 = ops.cast(self.beta_1, variable.dtype), ops.cast(self.beta_2, variable.dtype)

        # Threshold uses v_hat_{t-1} 
        bc_prev = 1.0 / (1.0 - ops.power(b2, ops.maximum(t - 1.0, 1.0)))
        thr = ops.maximum(self.clip_k * ops.sqrt(v * bc_prev), self.clip_min)

        active = ops.cast(t > self.warmup_steps, variable.dtype)
        g_clip = ops.clip(g, -thr, thr)

        self.n_clipped.assign_add(active * ops.sum(ops.cast(ops.abs(g) > thr, "float32")))
        self.n_total.assign_add(active * ops.cast(ops.size(g), "float32"))
        g = active * g_clip + (1.0 - active) * g

        self.assign(m, b1 * m + (1.0 - b1) * g)
        self.assign(v, b2 * v + (1.0 - b2) * ops.square(g))
        m_hat = m / (1.0 - ops.power(b1, t))
        v_hat = v / (1.0 - ops.power(b2, t))
        self.assign_sub(variable, lr * m_hat / (ops.sqrt(v_hat) + self.epsilon))

    def get_config(self):
        return {**super().get_config(),
                "beta_1": self.beta_1, "beta_2": self.beta_2, "epsilon": self.epsilon,
                "clip_k": self.clip_k, "clip_min": self.clip_min, "warmup_steps": self.warmup_steps}
```