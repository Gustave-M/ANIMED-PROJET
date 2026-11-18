# Aleatoric Uncertainty Estimation with Test-Time Augmentation for Medical Image Segmentation with CNNs

**Authors:** Guotai Wang, Wenqi Li, Michael Aertsen, Jan Deprest, Sébastien Ourselin, Tom Vercauteren  
**Published in:** Neurocomputing 338 (2019) 34–45  
**DOI:** 10.1016/j.neucom.2019.01.103

---

## Overview

Deep CNNs achieve state-of-the-art performance on medical image segmentation, but they rarely provide uncertainty estimates alongside their predictions. This paper addresses that gap by analyzing and comparing two types of predictive uncertainty in CNN-based 2D and 3D medical image segmentation:

- **Epistemic uncertainty** (model uncertainty): uncertainty that can be explained away given sufficient training data. Estimated via **Test-Time Dropout (TTD)**.
- **Aleatoric uncertainty** (data uncertainty): uncertainty intrinsic to the input image, caused by noise and spatial transformations during acquisition. Estimated via **Test-Time Augmentation (TTA)**.

The core contribution is a formal mathematical framework for TTA as a method for aleatoric uncertainty estimation, and an empirical comparison of TTA vs. TTD on two segmentation tasks.

---

## Motivation

- Medical image datasets are small compared to natural image datasets, making uncertainty estimation especially important.
- Pixel-wise uncertainty can flag potential mis-segmentations and guide user interactions for refinement.
- Previous works (e.g., Roy et al., Nair et al.) explored only TTD-based (epistemic) uncertainty for segmentation.
- TTA had been used to improve accuracy but lacked a consistent mathematical or theoretical formulation.
- Aleatoric uncertainty should account for not only image noise but also spatial transformations (position, orientation, scale) that vary during acquisition.

---

## Image Acquisition Model

An observed image X is modeled as a transformed and noisy version of a latent canonical image X₀:

```
X = T_β(X₀) + e                (Eq. 1)
```

- **X₀**: the underlying latent image (hidden variable).
- **T_β**: a spatial transformation operator parametrized by **β** (rotation, scaling, flipping, translation).
- **e**: additive image noise.
- **β ~ p(β)** and **e ~ p(e)** are sampled from prior distributions.

The inverse gives the canonical image:
```
X₀ = T_β⁻¹(X − e)              (Eq. 2)
```

For segmentation, the label map Y is **equivariant** with the transformation: `Y = T_β(Y₀)`.

---

## Inference with Hidden Variables

Standard inference `Y = f(θ, X)` is biased because X depends on the specific transformation β and noise e applied. Instead, the goal is to infer Y from the latent X₀:

```
Y = T_β(Y₀) = T_β(f(θ, T_β⁻¹(X − e)))    (Eq. 4)
```

Since β and e are unknown, the prediction is treated as a distribution:

```
p(Y|X) = p(T_β(f(θ, T_β⁻¹(X − e)))),  β ~ p(β), e ~ p(e)    (Eq. 5)
```

The expected prediction E(Y|X) is approximated by **Monte Carlo simulation** over N samples.

---

## TTA — Test-Time Augmentation (Aleatoric Uncertainty)

### Principle

TTA estimates aleatoric uncertainty by sampling N random transformations and noise instances at test time, running the same pre-trained network on each augmented version of the input, and aggregating the resulting predictions.

### Forward pass for each sample n

```
y_n = T_βn( f( θ, T_βn⁻¹(X − e_n) ) )    (Eq. 7)
```

1. Sample **βn ~ p(β)** and **en ~ p(e)**.
2. Compute the de-transformed input: `T_βn⁻¹(X − en)`.
3. Run the network: `f(θ, ·)`.
4. Re-apply the transformation to the output: `T_βn(·)`.

### Aggregation

For regression:
```
Ŷ = E(Y|X) ≈ (1/N) Σ y_n    (Eq. 8)
```

For segmentation (discrete labels):
```
Ŷ = argmax Mode(y)            (Eq. 9)
```
which corresponds to majority voting across the N predictions.

### Uncertainty measure — Entropy

Pixel-wise entropy of the prediction distribution:
```
H(Y^i|X) ≈ − Σ_m p̂_m · ln(p̂_m)    (Eq. 12)
```
where `p̂_m` is the frequency of the m-th label class among the N samples for pixel i.

### Prior distributions (2D fetal brain experiment)

| Parameter | Distribution | Values |
|---|---|---|
| Flip f_l | Bernoulli | μ_f = 0.5 |
| Rotation r | Uniform | r₀ = 0, r₁ = 2π |
| Scale s | Uniform | s₀ = 0.8, s₁ = 1.2 |
| Noise e | Gaussian | μ_e = 0, σ_e = 0.05 |

For 3D brain tumor: flipping along each 3D axis, rotation r ~ U(0, 2π), scale s ~ U(0.8, 1.2), noise e ~ N(0, 0.05).

### Key properties of TTA

- Captures uncertainty from **both image noise and spatial transformations**.
- Operates entirely at **test time** using the same pre-trained network — no retraining needed.
- Higher mean Dice and larger variance than TTD: TTA explores a broader space of predictions.
- Leads to **fewer overconfident incorrect predictions** than TTD (see Fig. 4): when TTA uncertainty is low, the error rate increases more gradually than with TTD.

---

## TTD — Test-Time Dropout (Epistemic Uncertainty)

### Principle

TTD approximates Bayesian inference over network parameters θ using Monte Carlo dropout. During testing, dropout is kept active, randomly zeroing network weights according to a Bernoulli distribution. Each forward pass uses a different sampled parameter set θ_n.

### Mathematical formulation

The predictive distribution integrates over network parameters ω:
```
p(Y|X) = ∫ p(Y|X, ω) q(ω) dω    (Eq. 13)
```

where `q(θ)` is the approximating distribution (Bernoulli dropout), obtained by minimizing the KL divergence between `q(θ)` and the posterior `p(θ|training set)`.

Sampled via Monte Carlo:
```
y_n = f(θ_n, X),  θ_n ~ q(θ)
```

Dropout probability p = 0.5 (standard).

### Uncertainty measure

Same entropy formula as TTA (Eq. 12), applied to the N sampled predictions.

### Key properties of TTD

- Captures **model (epistemic) uncertainty**: uncertainty about which set of parameters best explains the training data.
- Uncertain pixels are predominantly at the **borders** of segmented structures (gradient regions), since those are most model-sensitive.
- When TTD uncertainty is low, it may still correspond to overconfident wrong predictions (steep error rate increase in Fig. 4a).
- TTD uncertainty tends to be spatially concentrated; it misses challenging regions away from borders.

---

## Hybrid Uncertainty: TTA + TTD

TTA and TTD can be combined: for each of the N Monte Carlo samples, both a random augmentation (TTA) and a random dropout mask (TTD) are applied simultaneously. This yields a **hybrid** uncertainty that blends aleatoric and epistemic components.

In practice, the hybrid uncertainty map is visually and quantitatively very similar to TTA alone, confirming that aleatoric effects dominate in these tasks.

---

## Structure-wise Uncertainty

To measure uncertainty at the structure (whole-organ) level rather than per-pixel, the **Volume Variation Coefficient (VVC)** is used:

```
VVC = σ_V / μ_V    (Eq. 14)
```

where μ_V and σ_V are the mean and standard deviation of the segmented structure volume across the N Monte Carlo simulations. VVC is dimensionless and size-agnostic.

TTA-based VVC shows a stronger correlation with structure-level segmentation error (1 − Dice) than TTD-based VVC, confirming that TTA is more informative for structure-wise uncertainty.

---

## Experiments

### Task 1: 2D Fetal Brain Segmentation (MRI)

- **Scanner:** 1.5 Tesla, SSFSE protocol
- **Dataset:** 60 fetuses (19–33 weeks), 2640 training / 278 validation / 1180 test slices
- **Networks:** FCN, U-Net, P-Net
- **N:** 20 Monte Carlo samples

**Table 1 — Best results (Tr+Aug, N=20):**

| Method | Dice (U-Net) | ASSD (U-Net) |
|---|---|---|
| Baseline | 91.93 ± 3.21% | 2.12 ± 2.23 mm |
| TTD | 92.00 ± 3.22% | 2.03 ± 2.13 mm |
| TTA | 92.88 ± 3.15%* | 1.70 ± 1.75 mm* |
| TTA + TTD | **92.90 ± 3.16%†** | **1.67 ± 1.76 mm†** |

\* significant vs baseline (p < 0.05); † significant vs Tr−Aug with TTA+TTD (p < 0.05)

### Task 2: 3D Brain Tumor Segmentation (Multi-modal MRI)

- **Dataset:** BraTS 2017, 285 studies (T1w, T1wce, T2w, FLAIR)
- **Networks:** 3D U-Net, V-Net, W-Net
- **N:** 40 Monte Carlo samples

**Table 2 — Best results (Tr+Aug, N=40, 3D U-Net):**

| Method | Dice | ASSD |
|---|---|---|
| Baseline | 88.43 ± 4.67% | 1.82 ± 1.17 mm |
| TTD | 88.52 ± 4.66% | 1.76 ± 1.14 mm |
| TTA | 89.41 ± 6.05%* | 1.45 ± 0.81 mm* |
| TTA + TTD | **89.60 ± 5.95%†** | **1.39 ± 0.76 mm†** |

---

## Key Findings

1. **TTA > TTD for segmentation accuracy**: TTA consistently yields higher Dice scores and lower ASSD than TTD, across all architectures and both tasks.
2. **TTA reduces overconfident errors**: TTA-based uncertainty has a smoother, more gradual increase of error rate with uncertainty level, meaning high-confidence TTA predictions are more reliable than high-confidence TTD predictions.
3. **TTA + TTD ≈ TTA**: Combining both methods gives a marginal but non-significant improvement over TTA alone (p > 0.05).
4. **N = 20–40 is sufficient**: Segmentation accuracy plateaus after N = 20 for 2D and N = 40 for 3D tasks.
5. **TTA better for structure-wise uncertainty**: TTA-based VVC correlates more strongly with structure-level error than TTD-based VVC.
6. **Aleatoric vs epistemic**: For non-border pixels (mis-segmented regions away from boundaries), TTD shows low uncertainty (overconfident), while TTA correctly flags those regions as uncertain.

---

## Limitations and Future Work

- The formulation focuses on reversible spatial transformations (flip, rotation, scale, translation); elastic deformations are a straightforward extension.
- The optimal N depends on the application; it should be tuned on a validation set.
- The framework is general and applicable beyond segmentation (classification, regression, detection).
