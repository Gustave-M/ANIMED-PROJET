"""Per-slice and per-patient Dice score tracking for segmentation inference."""
import numpy as np
import torch
from collections import defaultdict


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


class Dice3DAccumulator:
    """Accumulates per-slice predictions and labels per patient, then computes 3D Dice.

    Unlike MetricsAccumulator (which averages per-slice Dice), this stacks all slices
    of a patient into a 3D volume before computing Dice — giving the true volumetric score.
    """

    def __init__(self, num_classes: int, class_names: list[str] | None = None):
        self.num_classes = num_classes
        self.class_names = class_names or [f"class_{i}" for i in range(num_classes)]
        self._preds: dict[int, list] = {}   # {patient_id: [slice_pred (H,W), ...]}
        self._labels: dict[int, list] = {}  # {patient_id: [slice_label (H,W), ...]}

    def update(self, patient_id: int, pred: torch.Tensor, label: torch.Tensor):
        self._preds.setdefault(patient_id, []).append(pred.cpu())
        self._labels.setdefault(patient_id, []).append(label.squeeze().cpu())

    def compute(self) -> dict:
        """Stack slices per patient into 3D volumes, then compute Dice."""
        per_patient: dict[int, dict] = {}
        for pid in sorted(self._preds):
            pred_3d = torch.stack(self._preds[pid], dim=0)    # (D, H, W)
            label_3d = torch.stack(self._labels[pid], dim=0)  # (D, H, W)
            scores = dice_per_class(pred_3d, label_3d, self.num_classes)
            per_patient[pid] = {
                "mean_dice_fg": round(float(np.mean(scores[1:])), 4),
                "per_class": {self.class_names[c]: round(float(scores[c]), 4)
                              for c in range(self.num_classes)},
            }

        all_pc = np.array([[per_patient[p]["per_class"][n] for n in self.class_names]
                           for p in per_patient])  # (n_patients, n_classes)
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


class DiagnosticAccumulator:
    """Detailed per-slice diagnostic metrics: error decomposition, hallucination/miss detection,
    Dice distribution, and slice-presence buckets.

    Usage::
        acc = DiagnosticAccumulator(num_classes=3, class_names=["bg", "liver", "spleen"])
        for slice_idx, (pred, label) in enumerate(slices):
            acc.update(patient_id=1, slice_idx=slice_idx, pred=pred, label=label)
        result = acc.compute()
        rows   = acc.iter_csv_rows()
    """

    def __init__(self, num_classes: int, class_names: list[str] | None = None):
        self.num_classes = num_classes
        self.class_names = class_names or [f"class_{i}" for i in range(num_classes)]
        # Flat list of per-(slice, class) records
        self._records: list[dict] = []

    def update(self, patient_id: int, slice_idx: int, pred: torch.Tensor, label: torch.Tensor) -> None:
        """Record diagnostic statistics for one slice.

        Args:
            patient_id: integer patient identifier.
            slice_idx:  index of the slice within the patient volume.
            pred:       integer class tensor, shape (H, W) or (1, H, W).
            label:      integer class tensor, shape (H, W) or (1, H, W).
        """
        pred = pred.squeeze()
        label = label.squeeze()

        # Compute dice for all classes in one call, then index per class
        dice_scores = dice_per_class(pred, label, self.num_classes)
        hw = int(label.numel())

        for c in range(self.num_classes):
            gt_mask = label == c
            pred_mask = pred == c

            gt_area = int(gt_mask.sum().item())
            pred_area = int(pred_mask.sum().item())
            tp = int((pred_mask & gt_mask).sum().item())
            fp = int((pred_mask & ~gt_mask).sum().item())
            fn = int((~pred_mask & gt_mask).sum().item())

            self._records.append({
                "patient_id": int(patient_id),
                "slice_idx": int(slice_idx),
                "class_idx": c,
                "class_name": self.class_names[c],
                "gt_area": gt_area,
                "pred_area": pred_area,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "dice": float(dice_scores[c]),
                "hw": hw,
            })

    def _aggregate_records(self, records: list[dict]) -> dict:
        """Aggregate a list of per-(slice,class) records into class_name -> class_metrics."""
        # Group by class
        by_class: dict[str, list[dict]] = defaultdict(list)
        for r in records:
            by_class[r["class_name"]].append(r)

        result = {}
        for class_name in self.class_names:
            recs = by_class.get(class_name, [])

            # --- aggregated pixel counts ---
            tp_total = sum(r["tp"] for r in recs)
            fp_total = sum(r["fp"] for r in recs)
            fn_total = sum(r["fn"] for r in recs)
            gt_area_total = sum(r["gt_area"] for r in recs)
            pred_area_total = sum(r["pred_area"] for r in recs)
            total_pixels = sum(r["hw"] for r in recs)

            # TN = total pixels - tp - fp - fn
            tn_total = total_pixels - tp_total - fp_total - fn_total

            # --- derived rates ---
            precision = round(float(tp_total / (tp_total + fp_total)), 4) if (tp_total + fp_total) > 0 else 1.0
            recall = round(float(tp_total / (tp_total + fn_total)), 4) if (tp_total + fn_total) > 0 else 1.0
            specificity = round(float(tn_total / (tn_total + fp_total)), 4) if (tn_total + fp_total) > 0 else 1.0
            over_seg_ratio = round(float(pred_area_total / gt_area_total), 4) if gt_area_total > 0 else None

            # --- area means ---
            gt_pos_areas = [r["gt_area"] for r in recs if r["gt_area"] > 0]
            pred_pos_areas = [r["pred_area"] for r in recs if r["pred_area"] > 0]
            gt_area_mean_per_slice_present = round(float(np.mean(gt_pos_areas)), 4) if gt_pos_areas else 0.0
            pred_area_mean_per_slice_present = round(float(np.mean(pred_pos_areas)), 4) if pred_pos_areas else 0.0

            # --- slice presence buckets ---
            gt_pos_pred_pos = sum(1 for r in recs if r["gt_area"] > 0 and r["pred_area"] > 0)
            gt_pos_pred_neg = sum(1 for r in recs if r["gt_area"] > 0 and r["pred_area"] == 0)
            gt_neg_pred_pos = sum(1 for r in recs if r["gt_area"] == 0 and r["pred_area"] > 0)
            gt_neg_pred_neg = sum(1 for r in recs if r["gt_area"] == 0 and r["pred_area"] == 0)

            hallucination_count = gt_neg_pred_pos
            miss_count = gt_pos_pred_neg

            # --- FP area on GT-absent slices ---
            fp_on_gt_absent = [r["fp"] for r in recs if r["gt_area"] == 0]
            mean_fp_area_on_gt_absent = round(float(np.mean(fp_on_gt_absent)), 4) if fp_on_gt_absent else 0.0

            # --- mean Dice on GT-present slices ---
            dice_on_gt_present = [r["dice"] for r in recs if r["gt_area"] > 0]
            mean_dice_on_gt_present = round(float(np.mean(dice_on_gt_present)), 4) if dice_on_gt_present else 1.0

            # --- Dice distribution (all slices in scope) ---
            all_dice = [r["dice"] for r in recs]
            if all_dice:
                arr = np.array(all_dice, dtype=float)
                dice_dist = {
                    "min": round(float(np.min(arr)), 4),
                    "p25": round(float(np.percentile(arr, 25)), 4),
                    "median": round(float(np.percentile(arr, 50)), 4),
                    "p75": round(float(np.percentile(arr, 75)), 4),
                    "max": round(float(np.max(arr)), 4),
                    "std": round(float(np.std(arr)), 4),
                    "frac_ge_0.5": round(float(np.mean(arr >= 0.5)), 4),
                    "frac_ge_0.7": round(float(np.mean(arr >= 0.7)), 4),
                    "frac_ge_0.9": round(float(np.mean(arr >= 0.9)), 4),
                }
            else:
                dice_dist = {
                    "min": 1.0, "p25": 1.0, "median": 1.0, "p75": 1.0, "max": 1.0,
                    "std": 0.0, "frac_ge_0.5": 1.0, "frac_ge_0.7": 1.0, "frac_ge_0.9": 1.0,
                }

            result[class_name] = {
                "tp": int(tp_total),
                "fp": int(fp_total),
                "fn": int(fn_total),
                "precision": precision,
                "recall": recall,
                "specificity": specificity,
                "over_seg_ratio": over_seg_ratio,
                "gt_area_total": int(gt_area_total),
                "pred_area_total": int(pred_area_total),
                "gt_area_mean_per_slice_present": gt_area_mean_per_slice_present,
                "pred_area_mean_per_slice_present": pred_area_mean_per_slice_present,
                "slice_buckets": {
                    "gt_pos_pred_pos": int(gt_pos_pred_pos),
                    "gt_pos_pred_neg": int(gt_pos_pred_neg),
                    "gt_neg_pred_pos": int(gt_neg_pred_pos),
                    "gt_neg_pred_neg": int(gt_neg_pred_neg),
                },
                "hallucination_count": int(hallucination_count),
                "miss_count": int(miss_count),
                "mean_fp_area_on_gt_absent": mean_fp_area_on_gt_absent,
                "mean_dice_on_gt_present": mean_dice_on_gt_present,
                "dice_distribution": dice_dist,
            }

        return result

    def compute(self) -> dict:
        """Aggregate all stored records into global and per-patient diagnostics.

        Returns::
            {
              "global":      { "per_class": { class_name: <class_metrics>, ... } },
              "per_patient": { "<patient_id>": { "per_class": { class_name: <class_metrics>, ... } }, ... },
            }
        """
        # Per-patient aggregation
        by_patient: dict[int, list[dict]] = defaultdict(list)
        for r in self._records:
            by_patient[r["patient_id"]].append(r)

        per_patient_out = {}
        for pid in sorted(by_patient):
            per_patient_out[str(pid)] = {
                "per_class": self._aggregate_records(by_patient[pid]),
            }

        # Global aggregation (all records)
        global_out = {
            "per_class": self._aggregate_records(self._records),
        }

        return {
            "global": global_out,
            "per_patient": per_patient_out,
        }

    def iter_csv_rows(self) -> list[dict]:
        """Return one row per (slice, class) record.

        Columns (in order): patient_id, slice_idx, class_idx, class_name,
        gt_area, pred_area, tp, fp, fn, dice.
        Caller may prepend a 'mode' column before writing to CSV.
        """
        columns = ["patient_id", "slice_idx", "class_idx", "class_name",
                   "gt_area", "pred_area", "tp", "fp", "fn", "dice"]
        return [{col: r[col] for col in columns} for r in self._records]


if __name__ == "__main__":
    import pprint

    print("=" * 60)
    print("DiagnosticAccumulator smoke test")
    print("=" * 60)

    acc = DiagnosticAccumulator(num_classes=3, class_names=["background", "liver", "spleen"])

    # Slice 0 — patient 1: liver present and correctly predicted
    pred0 = torch.zeros((4, 4), dtype=torch.long)
    pred0[1:3, 1:3] = 1  # predict liver in a 2x2 patch
    label0 = torch.zeros((1, 4, 4), dtype=torch.long)
    label0[0, 1:3, 1:3] = 1  # GT liver matches
    acc.update(patient_id=1, slice_idx=0, pred=pred0, label=label0)

    # Slice 1 — patient 1: spleen hallucination (GT is all background, model predicts spleen)
    pred1 = torch.zeros((4, 4), dtype=torch.long)
    pred1[0:2, 0:2] = 2  # hallucinate spleen
    label1 = torch.zeros((1, 4, 4), dtype=torch.long)  # GT: all background
    acc.update(patient_id=1, slice_idx=1, pred=pred1, label=label1)

    # Slice 2 — patient 1: liver missed (GT has liver, model predicts all background)
    pred2 = torch.zeros((4, 4), dtype=torch.long)
    label2 = torch.zeros((1, 4, 4), dtype=torch.long)
    label2[0, 2:4, 2:4] = 1  # GT liver, not predicted
    acc.update(patient_id=1, slice_idx=2, pred=pred2, label=label2)

    result = acc.compute()

    print("\n--- Spleen diagnostics (global) ---")
    pprint.pprint(result["global"]["per_class"]["spleen"])

    spleen_global = result["global"]["per_class"]["spleen"]
    liver_global = result["global"]["per_class"]["liver"]
    print(f"\nspleen hallucination_count (expect 1): {spleen_global['hallucination_count']}")
    print(f"liver miss_count (expect 1):           {liver_global['miss_count']}")

    assert spleen_global["hallucination_count"] == 1, "FAIL: spleen hallucination_count != 1"
    assert liver_global["miss_count"] == 1, "FAIL: liver miss_count != 1"
    print("\nAssertions passed.")

    print("\n--- First 3 CSV rows ---")
    rows = acc.iter_csv_rows()
    for row in rows[:3]:
        print(row)
