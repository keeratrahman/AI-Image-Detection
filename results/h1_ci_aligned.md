# H1: DeiT-S minus ResNet-50 AUC gap (far generators, aligned test)

**gap = 1.5 [1.0, 2.1]  seed std = 4.3** (AUC points; 95% paired bootstrap CI, 10000 resamples)

H1 rule: gap >= 3 points and CI excludes 0 -> **NOT SUPPORTED**

| generator | DeiT-S AUC | ResNet-50 AUC | gap (pts) |
|---|---|---|---|
| test_adm | 0.8784 | 0.8894 | -1.1 |
| test_glide | 0.9132 | 0.8776 | +3.6 |
| test_vqdm | 0.9275 | 0.8973 | +3.0 |
| test_midjourney | 0.9731 | 0.9758 | -0.3 |
| test_biggan | 0.6747 | 0.6503 | +2.4 |
| **mean** | 0.8734 | 0.8581 | +1.5 |

Seeds: 3 DeiT-S, 3 ResNet-50.
Per-seed gaps: +1.7, -2.9, +5.8

Runs:
- ViT: `runs_final/A_deit-s_in1k_jpeg-crop_lr3e-5_s0`
- ViT: `runs_final/A_deit-s_in1k_jpeg-crop_lr3e-5_s1`
- ViT: `runs_final/A_deit-s_in1k_jpeg-crop_lr3e-5_s2`
- CNN: `runs_final/A_resnet50_in1k_jpeg-crop_lr1e-4_s0`
- CNN: `runs_final/A_resnet50_in1k_jpeg-crop_lr1e-4_s1`
- CNN: `runs_final/A_resnet50_in1k_jpeg-crop_lr1e-4_s2`

Command: `python scripts/bootstrap_ci.py --vit runs_final/A_deit-s_in1k_jpeg-crop_lr3e-5_s0 runs_final/A_deit-s_in1k_jpeg-crop_lr3e-5_s1 runs_final/A_deit-s_in1k_jpeg-crop_lr3e-5_s2 --cnn runs_final/A_resnet50_in1k_jpeg-crop_lr1e-4_s0 runs_final/A_resnet50_in1k_jpeg-crop_lr1e-4_s1 runs_final/A_resnet50_in1k_jpeg-crop_lr1e-4_s2 --condition aligned --out results/h1_ci_aligned.md`
Generated: 2026-11-30T21:44:58+00:00
