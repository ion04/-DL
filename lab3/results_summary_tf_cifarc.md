# Lab 3: NoisyNet on CIFAR-10-C (TensorFlow)

| Model | Clean Acc | Corrupted Acc | Best Val | Time |
|-------|-----------|---------------|----------|------|
| Standard + Adam | 0.5140 | 0.4493 | 0.5180 | 17.4s |
| Standard + AdamClip | 0.4950 | 0.4607 | 0.5040 | 15.4s |
| NoisyNet + Adam | 0.5010 | 0.4122 | 0.5090 | 14.3s |
| NoisyNet + Adam (clipnorm) | 0.4880 | 0.4010 | 0.4960 | 15.6s |
| NoisyNet + AdamClip | 0.5190 | 0.4229 | 0.5270 | 16.2s |
