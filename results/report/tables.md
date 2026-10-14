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

## Exp 2: base denoiser output (first frame + instruction text)

### Table 2.1 Summary

| latent | shape (C x T x H x W) | clips | angles | mean angle (deg) | median (deg) | mean cos | rho mean |
|---|---|---|---|---|---|---|---|
| base denoiser output | 16 x 24 x 88 x 160 | 100 | 717 | 104.8 | 105.4 | -0.255 | 0.405 |
| encoder output of the real clip, same frames | 16 x 4-20 x 88 x 160 | 100 | 717 | 106.4 | 107.1 | -0.279 | 0.549 |

### Table 2.2 Output vs real clip, per-clip means

| clips | real clip (deg) | base denoiser output (deg) | mean difference (deg) | clips where the output is straighter | Wilcoxon p |
|---|---|---|---|---|---|
| 100 | 105.9 | 104.5 | -1.4 | 61% | 0.0017 |

### Table 2.3 Curvature of the clean-latent estimate along the denoising steps

| step | sigma | mean angle (deg) | 95% CI |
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

## Exp 3: action-conditioned denoiser output (first frame + robot actions)

### Table 3.1 Summary

| latent | shape (C x T x H x W) | clips | angles | mean angle (deg) | median (deg) | mean cos | rho mean |
|---|---|---|---|---|---|---|---|
| action denoiser output | 16 x 4 x 32 x 40 | 100 | 200 | 103.5 | 103.2 | -0.231 | 0.703 |
| encoder output of the real clip, same frames | 16 x 4 x 32 x 40 | 100 | 200 | 107.9 | 108.4 | -0.306 | 0.733 |

### Table 3.2 Output vs real clip, per-clip means

| clips | real clip (deg) | action denoiser output (deg) | mean difference (deg) | clips where the output is straighter | Wilcoxon p |
|---|---|---|---|---|---|
| 100 | 107.9 | 103.5 | -4.4 | 80% | 1.2e-10 |

### Table 3.3 Curvature of the clean-latent estimate along the denoising steps

| step | sigma | mean angle (deg) | 95% CI |
|---|---|---|---|
| 0 | 0.999 | 113.9 | 0.9 |
| 1 | 0.993 | 114.1 | 0.9 |
| 2 | 0.987 | 114.4 | 0.8 |
| 3 | 0.981 | 114.7 | 0.8 |
| 4 | 0.974 | 114.9 | 0.8 |
| 5 | 0.967 | 115.1 | 0.8 |
| 6 | 0.960 | 115.3 | 0.8 |
| 7 | 0.952 | 115.5 | 0.7 |
| 8 | 0.943 | 115.8 | 0.7 |
| 9 | 0.935 | 115.9 | 0.7 |
| 10 | 0.925 | 116.1 | 0.7 |
| 11 | 0.915 | 116.3 | 0.7 |
| 12 | 0.905 | 116.4 | 0.7 |
| 13 | 0.894 | 116.6 | 0.7 |
| 14 | 0.882 | 116.7 | 0.7 |
| 15 | 0.869 | 116.7 | 0.7 |
| 16 | 0.855 | 116.7 | 0.7 |
| 17 | 0.840 | 116.6 | 0.7 |
| 18 | 0.824 | 116.5 | 0.7 |
| 19 | 0.807 | 116.3 | 0.7 |
| 20 | 0.789 | 116.0 | 0.7 |
| 21 | 0.768 | 115.6 | 0.8 |
| 22 | 0.746 | 115.0 | 0.8 |
| 23 | 0.722 | 114.3 | 0.9 |
| 24 | 0.695 | 113.4 | 0.9 |
| 25 | 0.666 | 112.3 | 1.0 |
| 26 | 0.633 | 111.0 | 1.1 |
| 27 | 0.596 | 109.4 | 1.2 |
| 28 | 0.555 | 107.6 | 1.3 |
| 29 | 0.508 | 105.9 | 1.4 |
| 30 | 0.454 | 104.3 | 1.4 |
| 31 | 0.391 | 103.3 | 1.5 |
| 32 | 0.318 | 102.9 | 1.6 |
| 33 | 0.232 | 103.0 | 1.7 |
| 34 | 0.128 | 103.2 | 1.7 |
| final | 0.000 | 103.2 | n/a |

## All latents

| latent | shape (C x T x H x W) | clips | angles | mean angle (deg) | median (deg) | mean cos | rho mean |
|---|---|---|---|---|---|---|---|
| raw pixels of the real clip | 3 x T x 256 x 320 | 100 | 692 | 107.3 | 105.9 | -0.291 | 0.622 |
| Exp 1: encoder output | 16 x 4-13 x 32 x 40 | 100 | 692 | 110.0 | 109.7 | -0.338 | 0.566 |
| Exp 2: base denoiser output | 16 x 24 x 88 x 160 | 100 | 717 | 104.8 | 105.4 | -0.255 | 0.405 |
| Exp 3: action denoiser output | 16 x 4 x 32 x 40 | 100 | 200 | 103.5 | 103.2 | -0.231 | 0.703 |
