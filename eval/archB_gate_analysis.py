"""Compute per-seed Stage-1 gate metrics from an already-completed
milestone-eval JSON directory (archB_ablation_eval.py output): best-gated
checkpoint, final checkpoint, first iteration passing the nominal Stage-1
gate, gate-retention rate after first passing, and maximum late-training
regression -- per the user's explicit request.

Nominal Stage-1 gate (operationalized from PLAN.md's documented
criteria: "fall rate <~2%, no persistent signed roll/pitch bias, bounded
tilt, acceptable vx/vy/yaw tracking, hand error no worse than the
frozen-controller baseline, no persistent saturation"), evaluated on the
two conditions with real fall risk (condition_D, fixed_symmetric_zero_vel),
averaged over eval seeds:
  - fall_rate <= 0.02 on BOTH conditions
  - |roll_deg_mean| <= 2.0 on BOTH conditions
  - max_tilt_deg_mean <= 15.0 on BOTH conditions
  - hand err <= 0.25 (generous margin over the ~0.21m baseline)
  - leg_waist_saturation_mean <= 0.05

Usage: python3 archB_gate_analysis.py <eval_json_dir> <label>
"""
import sys
import json
import glob
import collections

CHECKPOINT_ORDER = ["model_init", "model_250", "model_500", "model_1000", "model_2000", "model_2999"]
ITER_OF = {"model_init": -1, "model_250": 250, "model_500": 500, "model_1000": 1000, "model_2000": 2000, "model_2999": 2999}
FALL_RISK_CONDITIONS = ["condition_D", "fixed_symmetric_zero_vel"]

GATE_FALL_MAX = 0.02
GATE_ROLL_ABS_MAX = 2.0
GATE_TILT_MAX = 15.0
GATE_HAND_ERR_MAX = 0.25
GATE_SAT_MAX = 0.05


def avg(items, key):
    return sum(i[key] for i in items) / len(items)


def load(eval_json_dir):
    files = glob.glob(f"{eval_json_dir}/*.json")
    data = collections.defaultdict(lambda: collections.defaultdict(list))
    for f in files:
        d = json.load(open(f))
        ckpt = d["checkpoint"].split("/")[-1].replace(".pt", "")
        cond = d["condition"]
        data[ckpt][cond].append(d)
    return data


def checkpoint_passes(data, ckpt):
    for cond in FALL_RISK_CONDITIONS:
        items = data[ckpt].get(cond)
        if not items:
            return False, f"missing {cond}"
        if avg(items, "fall_rate") > GATE_FALL_MAX:
            return False, f"{cond} fall_rate {avg(items,'fall_rate'):.3f} > {GATE_FALL_MAX}"
        if abs(avg(items, "roll_deg_mean")) > GATE_ROLL_ABS_MAX:
            return False, f"{cond} |roll_mu| {abs(avg(items,'roll_deg_mean')):.2f} > {GATE_ROLL_ABS_MAX}"
        if avg(items, "max_tilt_deg_mean") > GATE_TILT_MAX:
            return False, f"{cond} max_tilt {avg(items,'max_tilt_deg_mean'):.2f} > {GATE_TILT_MAX}"
        hand_err = (avg(items, "left_hand_err_mean") + avg(items, "right_hand_err_mean")) / 2
        if hand_err > GATE_HAND_ERR_MAX:
            return False, f"{cond} hand_err {hand_err:.3f} > {GATE_HAND_ERR_MAX}"
        if avg(items, "leg_waist_saturation_mean") > GATE_SAT_MAX:
            return False, f"{cond} leg_sat {avg(items,'leg_waist_saturation_mean'):.3f} > {GATE_SAT_MAX}"
    return True, "pass"


def main(eval_json_dir, label):
    data = load(eval_json_dir)
    present_ckpts = [c for c in CHECKPOINT_ORDER if c in data]

    print(f"=== {label} ({eval_json_dir}) ===")
    pass_flags = {}
    for ckpt in present_ckpts:
        passed, reason = checkpoint_passes(data, ckpt)
        pass_flags[ckpt] = passed
        fall_d = avg(data[ckpt]["condition_D"], "fall_rate") if "condition_D" in data[ckpt] else float("nan")
        fall_fs = avg(data[ckpt]["fixed_symmetric_zero_vel"], "fall_rate") if "fixed_symmetric_zero_vel" in data[ckpt] else float("nan")
        print(f"  {ckpt:14} iter={ITER_OF[ckpt]:5} fall_D={fall_d:.3f} fall_FS={fall_fs:.3f} PASS={passed} ({reason if not passed else ''})")

    first_pass_ckpt = next((c for c in present_ckpts if pass_flags[c]), None)
    first_pass_iter = ITER_OF[first_pass_ckpt] if first_pass_ckpt else None

    if first_pass_ckpt is not None:
        idx = present_ckpts.index(first_pass_ckpt)
        later_ckpts = present_ckpts[idx + 1:]
        if later_ckpts:
            retained = sum(1 for c in later_ckpts if pass_flags[c])
            retention_rate = retained / len(later_ckpts)
        else:
            retention_rate = None  # nothing after first-pass to check
    else:
        retention_rate = None

    # Max late-training regression: largest fall_rate seen (either fall-risk
    # condition) AFTER the checkpoint with the lowest combined fall rate.
    combined_fall = {c: (avg(data[c]["condition_D"], "fall_rate") + avg(data[c]["fixed_symmetric_zero_vel"], "fall_rate")) / 2
                      for c in present_ckpts if "condition_D" in data[c] and "fixed_symmetric_zero_vel" in data[c]}
    best_ckpt = min(combined_fall, key=combined_fall.get)
    best_idx = present_ckpts.index(best_ckpt)
    after_best = present_ckpts[best_idx + 1:]
    max_regression = max((combined_fall[c] - combined_fall[best_ckpt] for c in after_best), default=0.0)

    print(f"\nfirst_pass_checkpoint: {first_pass_ckpt} (iter {first_pass_iter})")
    print(f"gate_retention_rate_after_first_pass: {retention_rate}")
    print(f"best_combined_fall_checkpoint: {best_ckpt} (combined fall {combined_fall[best_ckpt]:.4f})")
    print(f"max_late_training_regression (fall_rate pts, after best): {max_regression:.4f}")
    print(f"final_checkpoint (model_2999) combined_fall: {combined_fall.get('model_2999', float('nan')):.4f}")

    return {
        "label": label, "first_pass_checkpoint": first_pass_ckpt, "first_pass_iter": first_pass_iter,
        "gate_retention_rate": retention_rate, "best_combined_fall_checkpoint": best_ckpt,
        "max_late_training_regression": max_regression,
    }


if __name__ == "__main__":
    eval_json_dir, label = sys.argv[1], sys.argv[2]
    main(eval_json_dir, label)
