# Latents of Cosmos-Predict2.5-2B on Bridge

Turn angle: angle between consecutive steps of the latent path (0 straight, 90 unrelated, >90 partly turning back). rho: Spearman correlation of latent distance with end-effector distance.

## Exp 1: VAE encoder output

### Table 1.1 Summary

| latent | shape (C x T x H x W) | clips | angles | mean angle (deg) | median (deg) | mean cos | rho mean |
|---|---|---|---|---|---|---|---|
| encoder output, real clip | 16 x 4-13 x 32 x 40 | 100 | 692 | 110.0 | 109.7 | -0.338 | 0.566 |
| raw pixels at the same times | 3 x T x 256 x 320 | 100 | 692 | 107.3 | 105.9 | -0.291 | 0.622 |

### Table 1.2 Encoder output vs raw pixels, same clips and times

| representation | clips | mean of clip means (deg) | 95% CI |
|---|---|---|---|
| pixels, every frame | 100 | 97.8 | 0.6 |
| pixels at the latent frames' times | 100 | 106.9 | 0.8 |
| pixels, mean of each 4-frame group | 100 | 93.7 | 1.1 |
| encoder, each frame alone, same times | 100 | 108.7 | 0.6 |
| encoder output (what the DiT uses) | 100 | 109.9 | 0.7 |
| encoder output without latent frame 0 | 100 | 110.4 | 0.9 |

## Exp 2: base denoiser output (first frame + instruction text, guidance 3)

### Table 2.1 Summary

| latent | shape (C x T x H x W) | clips | angles | mean angle (deg) | median (deg) | mean cos | rho mean |
|---|---|---|---|---|---|---|---|
| base denoiser output | 16 x 4-20 x 88 x 160 | 100 | 717 | 104.8 | 105.4 | -0.255 | 0.405 |
| encoder output of the real clip, same frames | 16 x 4-20 x 88 x 160 | 100 | 717 | 106.4 | 107.1 | -0.279 | 0.549 |

### Table 2.2 Output vs real clip, per-clip means

| clips | real clip (deg) | base denoiser output (deg) | mean difference (deg) | clips where the output is straighter | Wilcoxon p |
|---|---|---|---|---|---|
| 100 | 105.9 | 104.5 | -1.4 | 61% | 0.0017 |

### Table 2.3 Curvature of the clean-latent estimate along the denoising steps

One row per recorded estimate, from pure noise to the output, on the generated latent frames only (without the conditioning frame), so the final row differs slightly from Table 2.1.

| recorded estimate | sigma | mean angle (deg) | 95% CI |
|---|---|---|---|
| 0 | 0.995 | 79.3 | 3.4 |
| 1 | 0.988 | 75.4 | 1.9 |
| 2 | 0.973 | 92.3 | 1.6 |
| 3 | 0.927 | 100.8 | 1.2 |
| 4 | 0.791 | 102.5 | 1.0 |
| 5 | 0.462 | 103.5 | 0.9 |
| 6 | 0.116 | 105.1 | 0.7 |
| 7 | 0.009 | 105.9 | 0.6 |
| final | 0.000 | 105.9 | n/a |

## Exp 3: action-conditioned denoiser output (first frame + robot actions, guidance 0)

### Table 3.1 Summary

| latent | shape (C x T x H x W) | clips | angles | mean angle (deg) | median (deg) | mean cos | rho mean |
|---|---|---|---|---|---|---|---|
| action denoiser output | 16 x 4 x 32 x 40 | 100 | 200 | 106.9 | 107.1 | -0.289 | 0.730 |
| encoder output of the real clip, same frames | 16 x 4 x 32 x 40 | 100 | 200 | 107.9 | 108.4 | -0.306 | 0.733 |

### Table 3.2 Output vs real clip, per-clip means

| clips | real clip (deg) | action denoiser output (deg) | mean difference (deg) | clips where the output is straighter | Wilcoxon p |
|---|---|---|---|---|---|
| 100 | 107.9 | 106.9 | -1.0 | 91% | 4.7e-16 |

### Table 3.3 Curvature of the clean-latent estimate along the denoising steps

One row per recorded estimate, from pure noise to the output, on the generated latent frames only (without the conditioning frame), so the final row differs slightly from Table 3.1.

| recorded estimate | sigma | mean angle (deg) | 95% CI |
|---|---|---|---|
| 0 | 0.999 | 105.9 | 1.4 |
| 1 | 0.993 | 106.0 | 1.4 |
| 2 | 0.987 | 106.0 | 1.4 |
| 3 | 0.981 | 106.0 | 1.4 |
| 4 | 0.974 | 106.0 | 1.4 |
| 5 | 0.967 | 106.0 | 1.4 |
| 6 | 0.960 | 106.0 | 1.4 |
| 7 | 0.952 | 106.0 | 1.4 |
| 8 | 0.943 | 106.1 | 1.4 |
| 9 | 0.935 | 106.1 | 1.4 |
| 10 | 0.925 | 106.1 | 1.4 |
| 11 | 0.915 | 106.1 | 1.4 |
| 12 | 0.905 | 106.2 | 1.4 |
| 13 | 0.894 | 106.2 | 1.4 |
| 14 | 0.882 | 106.2 | 1.4 |
| 15 | 0.869 | 106.3 | 1.4 |
| 16 | 0.855 | 106.3 | 1.4 |
| 17 | 0.840 | 106.3 | 1.4 |
| 18 | 0.824 | 106.3 | 1.4 |
| 19 | 0.807 | 106.4 | 1.4 |
| 20 | 0.789 | 106.4 | 1.4 |
| 21 | 0.768 | 106.4 | 1.4 |
| 22 | 0.746 | 106.5 | 1.4 |
| 23 | 0.722 | 106.5 | 1.4 |
| 24 | 0.695 | 106.5 | 1.4 |
| 25 | 0.666 | 106.6 | 1.4 |
| 26 | 0.633 | 106.6 | 1.4 |
| 27 | 0.596 | 106.6 | 1.4 |
| 28 | 0.555 | 106.6 | 1.4 |
| 29 | 0.508 | 106.6 | 1.4 |
| 30 | 0.454 | 106.7 | 1.4 |
| 31 | 0.391 | 106.7 | 1.4 |
| 32 | 0.318 | 106.7 | 1.4 |
| 33 | 0.232 | 106.8 | 1.4 |
| 34 | 0.128 | 107.0 | 1.3 |
| final | 0.000 | 107.0 | n/a |

## All latents

| latent | shape (C x T x H x W) | clips | angles | mean angle (deg) | median (deg) | mean cos | rho mean |
|---|---|---|---|---|---|---|---|
| raw pixels of the real clip | 3 x T x 256 x 320 | 100 | 692 | 107.3 | 105.9 | -0.291 | 0.622 |
| Exp 1: encoder output | 16 x 4-13 x 32 x 40 | 100 | 692 | 110.0 | 109.7 | -0.338 | 0.566 |
| Exp 2: base denoiser output | 16 x 4-20 x 88 x 160 | 100 | 717 | 104.8 | 105.4 | -0.255 | 0.405 |
| Exp 3: action denoiser output | 16 x 4 x 32 x 40 | 100 | 200 | 106.9 | 107.1 | -0.289 | 0.730 |
