# Report: what each file shows

Three latents were taken out of Cosmos-Predict2.5-2B for the same Bridge clips. Each is a sequence of latent frames over time; every figure asks how straight that sequence moves (turn angle between consecutive steps: 0 straight, 90 unrelated, >90 partly turning back). All numbers are in `tables.md`. This file is written by `scripts/report.py`.

Colours: blue = encoder output of the real clip, orange = base denoiser output, aqua = action denoiser output, grey = raw pixels (reference only).

## exp1/  VAE encoder output of the real clip

Latent shape 16 x 4-13 x 32 x 40, 100 clips, mean turn angle 110.0 deg.

- `exp1_fig1_curvature`: distribution of turn angles of the encoder output (left) and how well latent distances follow the arm (right); raw pixels of the same frames as a reference row.
- `exp1_fig2_pixel_reference`: mean turn angle of the encoder output next to the raw video measured the same way, to judge whether the encoder adds or removes curvature.
- `exp1_fig3_examples`: three clips: the gripper path from the dataset and the encoder output's path (2-D view).

## exp2/  base 2B denoiser output, given first frame + instruction text

Latent shape 16 x 4-20 x 88 x 160 (the latent frames the real clip also has), 100 clips, guidance 3. Mean turn angle over all angles: output 104.8 deg, encoder output of the real clip on the same frames 106.4 deg. Mean of clip means: 105.9 -> 104.5 deg (-1.4 deg), output straighter in 61% of clips, Wilcoxon p = 0.0017.

- `exp2_fig1_curvature`: turn angles and arm-tracking of the denoiser output next to the encoder output of the real clip over the same frames.
- `exp2_fig2_vs_real_clip`: one dot per clip, real (x) vs denoiser output (y); below the diagonal = the output is straighter for that clip.
- `exp2_fig3_denoising_steps`: during sampling the model keeps estimating the finished latent; this is the turn angle of the recorded estimates from pure noise (left) to finished (right), on the generated latent frames only.
- `exp2_fig4_examples`: three clips: gripper path, and the real vs generated latent paths (2-D view).

## exp3/  action-conditioned denoiser output, given first frame + real robot actions

Latent shape 16 x 4 x 32 x 40 (the latent frames the real clip also has), 100 clips, guidance 0. Mean turn angle over all angles: output 106.9 deg, encoder output of the real clip on the same frames 107.9 deg. Mean of clip means: 107.9 -> 106.9 deg (-1.0 deg), output straighter in 91% of clips, Wilcoxon p = 4.7e-16.

- `exp3_fig1_curvature`: turn angles and arm-tracking of the denoiser output next to the encoder output of the real clip over the same frames.
- `exp3_fig2_vs_real_clip`: one dot per clip, real (x) vs denoiser output (y); below the diagonal = the output is straighter for that clip.
- `exp3_fig3_denoising_steps`: during sampling the model keeps estimating the finished latent; this is the turn angle of the recorded estimates from pure noise (left) to finished (right), on the generated latent frames only.
- `exp3_fig4_examples`: three clips: gripper path, and the real vs generated latent paths (2-D view).

## comparison/

- `comparison_fig1_all_latents`: the three latents (encoder output, base denoiser output, action denoiser output) and raw pixels in one figure.
