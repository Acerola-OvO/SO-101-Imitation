"""Action-pair metrics shared by DP and SmolVLA; alignment stays with each policy."""

import numpy as np


class ActionMetrics:
    """Accumulate valid predicted-action/target pairs, including overlapping windows."""

    def __init__(self, names, ranges, gripper):
        self.names, self.ranges, self.gripper = list(names), np.asarray(ranges), gripper
        if len(names) != len(self.ranges) or not np.all(self.ranges > 0):
            raise ValueError("Action ranges must be positive and match feature names")
        self.errors, self.opening_errors = [], []

    def update(self, predicted, target, valid, opening):
        if predicted.shape != target.shape or valid.shape != target.shape[:2] or opening.shape != valid.shape:
            raise ValueError("Prediction/target/mask shape mismatch")
        if not np.isfinite(predicted).all() or not np.isfinite(target).all():
            raise ValueError("Actions must be finite")
        error = np.asarray(predicted - target, dtype=np.float64)
        self.errors.append(error[valid])
        self.opening_errors.append(error[:, :, self.gripper][opening & valid])

    def summary(self):
        errors = np.concatenate(self.errors) if self.errors else np.empty((0, len(self.names)))
        if not len(errors):
            raise ValueError("No valid action pairs")
        opening = np.concatenate(self.opening_errors)
        absolute = np.abs(errors)
        return {
            "valid_action_pairs": len(errors),
            "normalized_mae": float((absolute / self.ranges).mean()),
            "per_joint_mae": dict(zip(self.names, absolute.mean(0).tolist())),
            "per_joint_rmse": dict(zip(self.names, np.sqrt((errors ** 2).mean(0)).tolist())),
            "per_joint_abs_error_p95": dict(zip(self.names, np.quantile(absolute, .95, axis=0).tolist())),
            "gripper_mae": float(absolute[:, self.gripper].mean()),
            "opening_action_pairs": len(opening),
            "opening_gripper_mae": float(np.abs(opening).mean()) if len(opening) else None,
            "opening_gripper_signed_error": float(opening.mean()) if len(opening) else None,
        }
