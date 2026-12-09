"""Per-slice and per-patient Dice score tracking for segmentation inference."""
import numpy as np
import torch


def dice_per_class(pred: torch.Tensor, label: torch.Tensor, num_classes: int, smooth: float = 1e-6) -> list[float]:
    """Dice score for each class. pred and label: integer tensors of any matching shape.

    Returns dice=1.0 for classes absent in both pred and label (Laplace smoothing).
    """
    pred = pred.reshape(-1)
    label = label.reshape(-1)
    scores = []
    for c in range(num_classes):
        p = pred == c
        g = label == c
        inter = (p & g).sum().item()
        union = p.sum().item() + g.sum().item()
        scores.append((2.0 * inter + smooth) / (union + smooth))
    return scores


class MetricsAccumulator:
    """Collects per-slice Dice scores grouped by patient, then aggregates to patient/global level."""

    def __init__(self, num_classes: int, class_names: list[str] | None = None):
        self.num_classes = num_classes
        self.class_names = class_names or [f"class_{i}" for i in range(num_classes)]
        self._slices: dict[int, list[list[float]]] = {}  # {patient_id: [[dice_c0, ...], ...]}

    def update(self, patient_id: int, pred: torch.Tensor, label: torch.Tensor):
        """Add one slice's prediction and ground truth."""
        scores = dice_per_class(pred, label.squeeze(), self.num_classes)
        self._slices.setdefault(patient_id, []).append(scores)

    def compute(self) -> dict:
        """Aggregate: returns {global: {...}, per_patient: {patient_id: {...}}}."""
        per_patient: dict[int, dict] = {}
        for pid, slices in self._slices.items():
            arr = np.array(slices)          # (n_slices, num_classes)
            per_class = arr.mean(axis=0)    # mean Dice over all slices of this patient
            per_patient[pid] = {
                "mean_dice_fg": round(float(per_class[1:].mean()), 4),
                "n_slices": len(slices),
                "per_class": {self.class_names[c]: round(float(per_class[c]), 4)
                              for c in range(self.num_classes)},
            }

        # Average per-class Dice over patients (each patient counts equally)
        all_pc = np.array([[per_patient[p]["per_class"][n] for n in self.class_names]
                           for p in per_patient])   # (n_patients, num_classes)
        global_pc = all_pc.mean(axis=0)

        return {
            "global": {
                "mean_dice_fg": round(float(global_pc[1:].mean()), 4),
                "n_patients": len(per_patient),
                "per_class": {self.class_names[c]: round(float(global_pc[c]), 4)
                              for c in range(self.num_classes)},
            },
            "per_patient": {str(pid): v for pid, v in sorted(per_patient.items())},
        }
