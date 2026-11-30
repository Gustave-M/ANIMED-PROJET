"""Entraînement du U-Net : métrique, losses, boucle."""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


def confusion_counts(
    pred: torch.Tensor, target: torch.Tensor, n_classes: int = 5
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """pred, target : masques d'entiers de même forme. Renvoie (tp, fp, fn), trois tenseurs (n_classes,) int64."""
    tp = torch.zeros(n_classes, dtype=torch.long)
    fp = torch.zeros(n_classes, dtype=torch.long)
    fn = torch.zeros(n_classes, dtype=torch.long)
    for c in range(n_classes):
        tp[c] = ((pred == c) & (target == c)).sum()
        fp[c] = ((pred == c) & ~(target == c)).sum()
        fn[c] = (~(pred == c) & (target == c)).sum()

    return (tp, fp, fn)


def dice_from_counts(tp: torch.Tensor, fp: torch.Tensor, fn: torch.Tensor) -> torch.Tensor:
    """Dice par classe (éq. 15) : 2TP / (2TP + FP + FN). NaN si la classe est absente partout."""
    tp = tp.float()
    fp = fp.float()
    fn = fn.float()

    return (2*tp)/(2*tp + fp + fn)

def one_hot(target: torch.Tensor, n_classes: int = 5) -> torch.Tensor:
    """(N, H, W) int64 -> (N, C, H, W) float32, avec un 1 sur le canal de la classe du pixel."""
    one_hot = F.one_hot(target, n_classes)
    one_hot = one_hot.permute(0, 3, 1, 2).float()
    return one_hot

def cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """logits (N, C, H, W), target (N, H, W). Moyenne sur les pixels de -log p(bonne classe)."""
    logs = F.log_softmax(logits, dim=1)
    c = logits.shape[1]
    c = one_hot(target, c)
    res = (logs * c).sum(dim=1)
    res_inve = (-1)*res
    res_mean = res_inve.mean()
    return res_mean


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """1 - moyenne, sur les classes 1..C-1 (sans le fond), du Dice « doux » calculé sur tout le batch."""
    p = F.softmax(logits, dim=1)
    c = logits.shape[1]
    g = one_hot(target, c)
    inter = (p*g).sum(dim=(0, 2, 3))
    sum_p = p.sum(dim=(0, 2, 3))
    sum_g = g.sum(dim=(0, 2, 3))

    dice = (2*inter+eps)/(sum_p + sum_g + eps)
    dice_mean = dice[1:].mean()
    return 1 - dice_mean
    



def seg_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """La loss d'entraînement : cross-entropy + soft Dice."""
    return cross_entropy(logits, target) + soft_dice_loss(logits, target)

def make_optimizer(model: nn.Module, lr: float = 1e-3, weight_decay: float = 1e-7) -> torch.optim.Optimizer:
    """Adam sur tous les poids du modèle, réglages de l'article (§4.1.1)."""
    optimizer = torch.optim.Adam(model.parameters(),
    lr=lr,
    weight_decay=weight_decay)
    return optimizer


def train_step(model: nn.Module, imgs: torch.Tensor, masks: torch.Tensor, optimizer: torch.optim.Optimizer, loss_fn=seg_loss) -> float:
    """Un pas de descente de gradient sur un batch. Renvoie la loss (float Python)."""
    model.train()
    optimizer.zero_grad()
    logits = model(imgs)
    loss = loss_fn(logits, masks)
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, n_classes: int = 5, device: str = "cpu") -> torch.Tensor:
    """Dice par classe (n_classes,) sur tout le loader : TP/FP/FN accumulés, puis un seul Dice."""
    model.eval() 
    tp = torch.zeros(n_classes, dtype=torch.long)
    fp = torch.zeros(n_classes, dtype=torch.long)
    fn = torch.zeros(n_classes, dtype=torch.long)

    for imgs, masks in loader:
        imgs = imgs.to(device)
        logits = model(imgs)
        pred = logits.argmax(dim=1)
        pred = pred.cpu()
        a, b, c = confusion_counts(pred, masks)
        tp += a
        fp += b
        fn += c
    
    return dice_from_counts(tp, fp, fn)


def evaluate_per_patient(
    model: nn.Module, val_dls: dict[int, DataLoader], n_classes: int = 5, device: str = "cpu"
) -> torch.Tensor:
    """Un Dice par patient et par classe : tenseur (P, n_classes), lignes dans l'ordre du dict."""
    liste = []
    for dl in val_dls.values():
        dice = evaluate(model, dl, n_classes, device)
        liste.append(dice)

    return torch.stack(liste)


def dice_mean_std(dice: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """dice (P, C) -> (moyenne (C,), écart-type (C,)) sur les patients, std avec division par n - 1."""
    return (dice.mean(dim=0), dice.std(dim=0))


def fit(model, train_dl, val_dls, n_epochs, ckpt_path, device="cpu",
lr=1e-3, weight_decay=1e-7):
    model = model.to(device)
    optimizer = make_optimizer(model, lr, weight_decay)
    historique = {"epoch": [], "train_loss": [], "val_dice": []}
    best = -1.0

    for epoch in range(1, n_epochs+1):
        losses = []
        for imgs, masks in train_dl:
            imgs, masks = imgs.to(device), masks.to(device)
            loss = train_step(model, imgs, masks, optimizer)
            losses.append(loss)
        dice = evaluate_per_patient(model, val_dls, device=device)
        score = dice[:, 1:].mean().item()
        historique["epoch"].append(epoch)
        historique["train_loss"].append(sum(losses)/len(losses))
        historique["val_dice"].append(dice.tolist())
        if score > best:
            best = score
            torch.save(model.state_dict(), ckpt_path)

    return historique
            

    



