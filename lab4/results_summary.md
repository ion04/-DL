# Lab 4: Conv VAE для CelebA Image Compression

## Статус

Выполнен **укороченный прогон на реальных CelebA**: 3 эпохи, подвыборка 20000 из 162770 train-изображений, полные val/test, время `49m26s`. Результаты записаны в `results.json`, чекпоинт и графики — в `lab4`.

Полный прогон на всех 162k изображениях и 20 эпохах по замеру занял бы около 40 часов, поэтому не запускался.

## Как запущено

```powershell
cd D:\ml_ds\DL\pytorch\lab4
& ..\.venv\Scripts\python.exe train_vae.py --epochs 3 --train-subset 20000
& ..\.venv\Scripts\python.exe train_vae.py --eval-only --eval-limit 32
& ..\.venv\Scripts\python.exe train_rd_sweep.py --epochs 3 --train-subset 20000 --eval-limit 512 --out-dir results
& ..\.venv\Scripts\python.exe baseline_rd.py --vae-summary results/rd_summary.json --out-dir results --eval-limit 512
& ..\.venv\Scripts\python.exe make_reconstructions.py --checkpoint results/lambda_0.04.pt --out results/reconstructions.png
```

Поддерживаются аргументы:

- `--epochs` — число эпох;
- `--train-subset` — размер случайной подвыборки train (фиксированный seed=42); без флага используется вся выборка;
- `--bpp-mode kl|file` — KL-оценка или реальный ANS-поток (по умолчанию `file`);
- `--latent-step`, `--max-symbol`, `--prior-sigma`, `--codec-verify` — параметры квантования и ANS;
- `--eval-only`, `--eval-limit` — пересчёт метрик с существующего чекпоинта без обучения.

## Настройка эксперимента

| Параметр | Значение |
|----------|----------|
| Данные | Реальные CelebA, `D:\ml_ds\DL\pytorch\data\celeba` |
| Train | 20000 из 162770 (подвыборка) |
| Valid / Test | 19867 / 19962 (полные) |
| Размер изображения | 128x128 |
| Архитектура | Conv VAE: 32->64->128->256, latent=128 |
| Upsampling | Transposed convolution |
| Эпохи | 3 |
| Batch size | 32 |
| LR | 1e-4, weight_decay=1e-5 |
| Gradient clipping | 1.0 |
| Loss | lambda*BPP + MSE + (1-MS-SSIM) + 0.1*LPIPS |
| Device | CUDA |
| Время | 49m26s |

## Динамика validation

| Эпоха | BPP | PSNR (dB) | MS-SSIM | LPIPS | Loss |
|-------|-----|-----------|---------|-------|------|
| 1 | 0.897 | 24.03 | 0.9483 | 0.1271 | 0.0773 |
| 2 | 0.926 | 26.22 | 0.9653 | 0.0808 | 0.0544 |
| 3 | 0.882 | 26.72 | 0.9684 | 0.0704 | 0.0496 |

## Test-метрики best model

| Метрика | Значение |
|---------|----------|
| BPP | 0.8783 |
| MSE | 0.0021 |
| PSNR | 26.7553 dB |
| MS-SSIM | 0.9687 |
| LPIPS | 0.0693 |
| Loss | 0.0491 |

MS-SSIM > 0.96 и PSNR ~26.8 dB соответствуют ожидаемому уровню для реальных CelebA и сильно лучше синтетического preliminary-прогона (10.80 dB).

## ANS-пересчёт метрик

С существующим чекпоинтом на 32 тестовых изображениях (`results_codec.json`):

| Метрика | Значение |
|---------|----------|
| BPP (ANS, file) | 2.6710 |
| BPP (KL) | 0.8545 |
| PSNR | 25.5744 dB |
| MS-SSIM | 0.9568 |
| LPIPS | 0.0795 |
| Clipped symbols | 0 |

Round-trip ANS проверен на каждой картинке; параметры: `latent_step=1.0`, `max_symbol=8`, `prior_sigma=0.5`.

## Средний RD-свип

`train_rd_sweep.py --epochs 3 --train-subset 20000 --eval-limit 512 --out-dir results`: 4 отдельные модели, фиксированный seed=42, суммарное время `69m10s`, тест на первых 512 изображениях test-сплита. Каждая модель обучалась со своим λ; BPP — реальный ANS-поток.

| Lambda | BPP (ANS) | BPP (KL) | PSNR (dB) | MS-SSIM | LPIPS | Время |
|--------|-----------|----------|-----------|---------|-------|-------|
| 0.04 | 2.0985 | 0.2596 | 25.07 | 0.9447 | 0.0965 | 22.0 min |
| 0.1 | 1.6967 | 0.1512 | 24.07 | 0.9303 | 0.1178 | 15.4 min |
| 0.25 | 1.4362 | 0.0922 | 22.79 | 0.9085 | 0.1528 | 16.1 min |
| 0.6 | 1.2875 | 0.0600 | 21.88 | 0.8893 | 0.1838 | 15.5 min |

Зависимость монотонная: рост λ уменьшает BPP и качество. Артефакты — в `results/` (`rd_summary.json`, `rd_summary.csv`, `rd_curves.png`, `lambda_*.pt`).

## JPEG/WebP-бейзлайн и BD-rate

`baseline_rd.py --vae-summary results/rd_summary.json --out-dir results --eval-limit 512`: JPEG/WebP кодируют те же 512 изображений 128×128, quality `1, 5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90`; BPP считается как размер файла × 8 / (H·W), метрики усредняются по изображениям. Результаты — в `results/baseline_summary.json`, кривые — в `results/rd_curves.png`.

| Кодек | Quality | BPP | PSNR (dB) | MS-SSIM | LPIPS |
|-------|---------|-----|-----------|---------|-------|
| JPEG | 5 | 0.5508 | 24.03 | 0.8895 | 0.2538 |
| JPEG | 15 | 0.7673 | 28.90 | 0.9601 | 0.0917 |
| WEBP | 1 | 0.2522 | 27.35 | 0.9431 | 0.1321 |
| WEBP | 5 | 0.3137 | 28.61 | 0.9584 | 0.0977 |

Аппроксимация BD-rate (`results/bd_rate.json`): среднее отношение BPP VAE к BPP бейзлайна на 9 точках внутри пересечения диапазонов качества. Положительное значение означает, что VAE тратит больше бит при том же качестве.

| Метрика | vs JPEG | vs WebP |
|---------|---------|---------|
| PSNR | +200.0% | нет пересечения диапазонов |
| MS-SSIM | +159.4% | +712.6% (пересечение 0.9431–0.9447) |
| LPIPS | +134.3% | +533.9% |

Вывод: на текущем укороченном обучении VAE заметно уступает классическим кодекам при равном качестве; для WebP по PSNR кривые не пересекаются.

## Rate-Distortion curves

| Lambda | BPP | PSNR | MS-SSIM | LPIPS |
|--------|-----|------|---------|-------|
| 0.001 | 0.8783 | 26.76 | 0.9687 | 0.0693 |
| 0.005 | 0.8783 | 26.76 | 0.9687 | 0.0693 |
| 0.01 | 0.8783 | 26.75 | 0.9687 | 0.0693 |
| 0.05 | 0.8783 | 26.75 | 0.9687 | 0.0693 |
| 0.1 | 0.8783 | 26.75 | 0.9687 | 0.0693 |
| 0.5 | 0.8783 | 26.76 | 0.9687 | 0.0693 |
| 1.0 | 0.8783 | 26.75 | 0.9687 | 0.0692 |

Кривая плоская: lambda меняется только при evaluate, а модель обучалась с фиксированным `lambda=0.01`. Настоящие RD-кривые получены отдельными моделями в `results/`.

## Оставшиеся ограничения

1. Обучено на 20000 из 162770 train-изображений, 3 эпохи вместо 20; полный прогон 162k/20 эпох не запускался.
2. RD-кривая в `results.json` точечная; настоящие зависимости есть в `results/`, но тоже на укороченных данных.
3. `maxunpool` в `UpConvBlock` не рабочий: энкодер не возвращает indices. Использовать `transposed`, `interpolate` или `subpixel`.
4. Исторические таблицы выше используют KL-based BPP. Новый ANS-пересчёт даёт реальный BPP 2.6710 на 32 изображениях; medium-свип считает реальный BPP на 512 изображениях.
5. VAE уступает JPEG/WebP при равном качестве; для WebP по PSNR нет пересечения диапазонов качества.

## Файлы

```text
lab4/
├── requirements.txt
├── train_vae.py          # полный/укороченный прогон на реальных CelebA
├── train_rd_sweep.py     # обучение отдельной модели на каждый lambda
├── baseline_rd.py        # JPEG/WebP-кривые и matched-quality BD-rate
├── codec.py              # квантование латента и ANS (constriction)
├── make_reconstructions.py # генерация сетки «оригинал / восстановление»
├── best_vae.pt
├── rd_curves.png
├── reconstructions.png
├── results.json
├── results_codec.json
├── results_summary.md
├── results/              # финальные результаты: rd_summary.*, baseline_summary.*, bd_rate.json, rd_curves.png, reconstructions.png, lambda_*.json, config.json
└── task.txt
```