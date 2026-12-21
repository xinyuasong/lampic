"""What a finding is known to cost in training, from lab runs, and which findings change what a signal means.

Lab source (Dec 2026): ACT trained on lerobot/aloha_sim_transfer_cube_human (50 human demos), one fault type
injected into the same 10 episodes, 3 seeds, each policy scored on 100 sim rollouts. Clean data scored 58.7%.
Seed spread on one arm reaches 35 points, so gaps under about 10 points can't be told from noise. One task, one
policy, so "no cost seen" means "not seen in that test", not "harmless everywhere".
"""

from __future__ import annotations

COSTS_SUCCESS = "costs success"
POSSIBLE_COST = "possible cost"
NO_COST_SEEN = "no cost seen"
NOT_MEASURED = "not measured"

# code -> (label, why). Only codes the lab run fired on the injected faults.
_LAB: dict[str, tuple[str, str]] = {
    "sign.inverted": (COSTS_SUCCESS,
                      "a gripper command flipped open/close in 10 of 50 takes dropped sim success from 58.7% to "
                      "38.3%, lower on all 3 seeds. Leaving those takes out gave 62.0%"),
    "idle.trailing": (POSSIBLE_COST,
                      "a 3 s still tail in 10 of 50 takes averaged 42.3% vs 58.7% clean, but most of the gap is one "
                      "seed (20%); the other two were within 6 points"),
    "spikes.glitch": (NO_COST_SEEN, "3-frame joint spikes in 10 of 50 takes averaged 60.3% vs 58.7% clean"),
    "video.black": (NO_COST_SEEN, "1.5 s of black frames in 10 of 50 takes averaged 60.0% vs 58.7% clean"),
    "video.frozen": (NO_COST_SEEN, "a 2 s frozen camera in 10 of 50 takes averaged 63.7% vs 58.7% clean"),
    "sign.command_lag": (NO_COST_SEEN, "commands 0.3 s late in 10 of 50 takes averaged 58.0% vs 58.7% clean"),
}
LAB_NOTE = "lab test, ACT on ALOHA sim transfer-cube, 3 seeds, 100 rollouts each"

# Findings where a signal means something other than what the model will assume (direction, units,
# order, which camera is which). The policy learns the wrong thing from every frame, not a few.
MEANING_CODES = frozenset({
    "sign.inverted", "sign.dataset_inverted", "sign.calibration_offset",
    "gripper.polarity_flip", "gripper.convention_mismatch", "gripper.scale_mixed", "gripper.range_mismatch",
    "schema.key_swap", "schema.name_order", "schema.camera_swap", "schema.camera_role_swap", "schema.camera_role",
    "spikes.quat_sign_flip", "integrity.arm_stopped_updating",
})


def training_cost(code: str) -> dict:
    """{"label": ..., "why": ...} for one finding code. "why" is empty when nothing was measured."""
    label, why = _LAB.get(code, (NOT_MEASURED, ""))
    return {"label": label, "why": f"{why} ({LAB_NOTE})" if why else ""}


def is_meaning(code: str) -> bool:
    return code in MEANING_CODES


def order_key(code: str) -> int:
    """Sort key that puts meaning faults first, then faults with a measured or possible cost, then the rest."""
    if is_meaning(code):
        return 0
    return 1 if _LAB.get(code, (NOT_MEASURED,))[0] in (COSTS_SUCCESS, POSSIBLE_COST) else 2


def hours(result) -> dict:
    """Recorded hours in the batch, how many of them are held back, and how many carry a fault with a
    measured training cost. Episodes that failed to load have no rows and count as 0 hours."""
    secs = {e.index: e.length / e.fps for e in result.dataset.episodes if e.fps and e.fps > 0}
    held = set(result.quarantined)
    costly = {f.episode for f in result.findings if f.episode is not None
              and f.severity in ("error", "warn") and training_cost(f.code)["label"] == COSTS_SUCCESS}
    total = sum(secs.values())
    held_s = sum(secs.get(i, 0.0) for i in held)
    return {
        "total": round(total / 3600, 4),
        "usable": round((total - held_s) / 3600, 4),
        "held_back": round(held_s / 3600, 4),
        "with_measured_cost": round(sum(secs.get(i, 0.0) for i in costly) / 3600, 4),
    }
