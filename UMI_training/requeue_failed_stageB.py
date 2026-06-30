from pathlib import Path
import json
import optuna
from optuna.trial import TrialState

ROOT = Path.cwd()

VARIANTS = [
    "main_d256_b4_r2",
    "shallow_d256_b2_r2",
    "deep_d256_b6_r2",
    "narrow_d192_b4_r2",
    "wide_d320_b4_r2",
    "wide_deep_d320_b6_r2",
    "mlpwide_d256_b4_r4",
]

PREFIX = "umiNorm_v1_b32_prb8_u34610_1dmrs_stageB"
DB_ROOT = ROOT / "UMI_training" / "optuna_db"
TARGET = 6


def canon(params):
    return json.dumps(params, sort_keys=True, default=str)


for variant in VARIANTS:
    study_name = f"{PREFIX}_{variant}"
    db = DB_ROOT / f"{study_name}.db"

    if not db.exists():
        print(f"[SKIP] {variant}: no Stage-B DB")
        continue

    study = optuna.load_study(
        study_name=study_name,
        storage=f"sqlite:///{db.resolve()}",
    )

    trials = study.get_trials(deepcopy=True)

    complete = [t for t in trials if t.state == TrialState.COMPLETE]
    pruned = [t for t in trials if t.state == TrialState.PRUNED]
    failed = [t for t in trials if t.state == TrialState.FAIL and t.params]
    waiting = [t for t in trials if t.state == TrialState.WAITING]
    running = [t for t in trials if t.state == TrialState.RUNNING]

    finished = len(complete) + len(pruned)
    active = len(waiting) + len(running)
    needed = max(0, TARGET - finished - active)

    print(
        f"[STATUS] {variant}: complete={len(complete)} "
        f"pruned={len(pruned)} failed={len(failed)} "
        f"waiting={len(waiting)} running={len(running)} "
        f"needed={needed}"
    )

    if running:
        print(f"[SKIP] {variant}: has RUNNING trials")
        continue

    if needed == 0:
        print(f"[SKIP] {variant}: enough finished/waiting trials")
        continue

    already_waiting = {canon(t.params) for t in waiting}
    queued = 0

    for old in failed:
        if queued >= needed:
            break
        if not old.params:
            continue
        if canon(old.params) in already_waiting:
            continue

        study.enqueue_trial(
            dict(old.params),
            user_attrs={
                "repair": "requeue_failed_stageB_trial",
                "old_trial_number": int(old.number),
            },
            skip_if_exists=False,
        )
        queued += 1

    print(f"[REQUEUED] {variant}: {queued}")

print("[DONE] Requeue pass complete.")
