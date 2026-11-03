# 0 — Setup

## 1. Une branche à toi

Tu es sur `testv1`. On travaille sur une branche dédiée pour ne rien casser :

```bash
git switch -c scratch-unet
```

## 2. Dépendances

Le `.venv` actuel a `nibabel`, `scikit-image`, `scikit-learn`… mais **pas torch**.

```bash
uv add torch pytest
```

Vérifie (tu es sur un Mac Apple Silicon → le backend GPU s'appelle **MPS**) :

```bash
uv run python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
```

Tu dois voir `True`. Dans tout le cours on choisira le device ainsi :

```python
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
```

## 3. ⚠️ Petit piège dans ton repo

Ton `.gitignore` contient `pyproject.toml` et `uv.lock`… alors qu'ils sont déjà suivis par git.
Résultat : git continue de suivre les modifs (un fichier déjà tracké n'est pas ignoré), mais c'est
trompeur pour tes coéquipiers. Les fichiers de dépendances **doivent** être versionnés pour que
tout le monde ait le même environnement → retire ces deux lignes du `.gitignore`.

## 4. Vérifier que les tests tournent

```bash
uv run pytest tests/test_01_unet.py -v
```

Tout doit être **rouge** (`NotImplementedError`) : c'est normal, c'est ton travail ! 🎯

➡️ Suite : [1.1 — DoubleConv](01_unet/1.1_double_conv.md)
