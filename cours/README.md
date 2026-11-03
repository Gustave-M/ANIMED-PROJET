# 🧠 Cours : U-Net, DataLoaders & incertitude (TTA / TTD) — from scratch

Objectif final : reproduire sur CHAOS (IRM T2, foie / reins / rate) la méthode de
**Wang et al., 2019 — *Aleatoric uncertainty estimation with test-time augmentation***
(`../sujet_projet_health.pdf`) :

- un **U-Net 2D** entraîné avec augmentation et dropout,
- 4 modes d'inférence : *baseline*, **TTD** (dropout au test), **TTA** (augmentation au test), **TTA+TTD**,
- des **cartes d'incertitude** pixel-wise (entropie, éq. 12) et structure-wise (VVC, éq. 14),
- une évaluation **Dice** (éq. 15) et **ASSD** (éq. 16).

## Comment ça marche (façon boot.dev)

Chaque leçon = un fichier `.md` à lire + une fonction / classe à compléter dans `animed/`
+ des tests qui jouent le rôle du bouton **Submit**.

```bash
# "Run" : lancer les tests d'une leçon
uv run pytest tests/test_01_unet.py -k l1 -v

# "Submit" : tout le chapitre doit être vert
uv run pytest tests/test_01_unet.py -v
```

Règles du jeu :
1. Lis la leçon **avant** d'ouvrir le fichier à compléter.
2. N'ouvre pas `Pytorch-UNet/` (la solution de référence de milesial) avant d'avoir fini le chapitre 1 😉
3. Quand une leçon est verte, reviens me voir : je relis ton code, on discute des choix, et on passe à la suite.

## Plan

| # | Chapitre | Leçons | Lien avec l'article |
|---|----------|--------|---------------------|
| 0 | [Setup](00_setup.md) | env, torch, branche git | — |
| 1 | [U-Net](01_unet/1.1_double_conv.md) | DoubleConv · Down · Up · UNet · MC-Dropout | §3.4, §4.1.1 (U-Net [31], dropout p=0.5) |
| 2 | [Données](02_data/2.1_load_normalize.md) | chargement + normalisation · resize · `Dataset` · split par patient · `DataLoader` | §4.1.1 (normalisation par stack) |
| 3 | Modèle d'acquisition *(à venir)* | flip / rotation / scale / bruit avec `affine_grid` + `grid_sample`, **et leur inverse** | §3.1, éq. (1)–(2) |
| 4 | Entraînement *(à venir)* | CE + Dice loss · Adam (lr 1e-3, wd 1e-7, batch 5) · overfit 1 batch · boucle train/val | §4.1.1 |
| 5 | Inférence & incertitude *(à venir)* | baseline · TTD · TTA · TTA+TTD · vote majoritaire · entropie · VVC | §3.2–3.5, éq. (7)–(14) |
| 6 | Évaluation *(à venir)* | Dice, ASSD, courbes Dice vs N, incertitude vs erreur | §4, éq. (15)–(16) |

> Pourquoi le chapitre 3 est séparé du chapitre 2 ? Parce que dans l'article, l'augmentation
> n'est pas qu'un "truc d'entraînement" : c'est un **modèle génératif de l'image** `X = T_β(X0) + e`
> qu'on doit savoir **échantillonner et inverser** au moment du test. On va donc la coder proprement
> une fois, et la réutiliser en train *et* en test.

## Progression

- [x] 0 — Setup
- [x] 1.1 — DoubleConv
- [x] 1.2 — Down
- [x] 1.3 — Up
- [x] 1.4 — UNet
- [x] 1.5 — MC Dropout
- [x] 2.1 — Charger & normaliser
- [ ] 2.2 — Resize
- [ ] 2.3 — Dataset
- [ ] 2.4 — Split par patient
- [ ] 2.5 — DataLoader
