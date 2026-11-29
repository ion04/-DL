# Lab 3: NoisyNet on CIFAR-10-C (TensorFlow)

**Data**: CIFAR-10 train (40k) / val (10k) / test (10k clean + 15 corruptions x 10k severity 5)

| Model | Clean Acc | Corrupted Acc | Best Val | Time |
|-------|-----------|---------------|----------|------|
| Standard + Adam | 0.6615 | 0.6309 | 0.6660 | 126.9s |
| Standard + AdamClip | 0.5851 | 0.5439 | 0.5914 | 142.9s |
| NoisyNet + Adam | 0.6743 | 0.6352 | 0.6824 | 130.2s |
| NoisyNet + Adam (clipnorm) | 0.6622 | 0.6260 | 0.6661 | 136.0s |
| NoisyNet + AdamClip | 0.5512 | 0.5067 | 0.5469 | 110.3s |
