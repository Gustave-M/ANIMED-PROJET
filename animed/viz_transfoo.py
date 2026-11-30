import math
import matplotlib.pyplot as plt
from augment import AugParams, affine_matrix, warp
from data import load_exam, normalize

img, _ = load_exam(1)
x = normalize(img)[18][None, None]
p = AugParams(angle=math.pi/6, scale=0.8)

aller = warp(x, affine_matrix(p), padding_mode="border")
retour = warp(aller, affine_matrix(p, inverse=True), padding_mode="border")

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, im, titre in zip(axes, [x, aller, retour], ["X", "T(X)", "Tinv(T(X))"]):
    ax.imshow(im[0, 0], cmap="gray")
    ax.set_title(titre)
    ax.axis("off")

plt.show()
