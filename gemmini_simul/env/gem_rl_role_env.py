from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces


def clamp_1_5(x: int) -> int:
    return max(1, min(5, int(x)))


@dataclass
class ProcessingOption:
    weight: float
    effect: Dict[str, int]
    exclude_condition: Callable[[Dict[str, int]], bool]
    tag: str


def weighted_sample_without_replacement(
    pool: Sequence[ProcessingOption], k: int, rng: np.random.Generator
) -> List[ProcessingOption]:
    items = list(pool)
    selected: List[ProcessingOption] = []
    for _ in range(min(int(k), len(items))):
        total = sum(float(o.weight) for o in items)
        if total <= 0:
            break
        r = float(rng.random()) * total
        acc = 0.0
        idx = 0
        for i, opt in enumerate(items):
            acc += float(opt.weight)
            if r <= acc:
                idx = i
                break
        selected.append(items.pop(idx))
    return selected


OPTION_TYPE_TO_ID = {
    "noop_keep": 0,
    "change_effect1": 1,
    "change_effect2": 2,
    "willpower": 3,
    "points": 4,
    "effect1_level": 5,
    "effect2_level": 6,
    "gold_state": 7,
    "rerolls": 8,
}
N_OPTION_TYPES = len(OPTION_TYPE_TO_ID)


def encode_option_onehot(opt: ProcessingOption) -> np.ndarray:
    vec = np.zeros(N_OPTION_TYPES + 1, dtype=np.float32)
    if not opt.effect:
        type_id = int(OPTION_TYPE_TO_ID.get(opt.tag, OPTION_TYPE_TO_ID["noop_keep"]))
        value = 0
    else:
        k, v = list(opt.effect.items())[0]
        type_id = int(OPTION_TYPE_TO_ID.get(k, OPTION_TYPE_TO_ID["noop_keep"]))
        value = int(v)
    vec[type_id] = 1.0
    vec[-1] = float(value)
    return vec


ROLE_TO_ID = {"dealer": 0, "support": 1}
ROLE_ID_TO_NAME = {v: k for k, v in ROLE_TO_ID.items()}

GEM_TYPE_TO_ID = {
    "stable": 0,  # 안정/침식
    "solid": 1,  # 견고/왜곡
    "immutable": 2,  # 불변/붕괴
}
GEM_TYPE_ID_TO_NAME = {v: k for k, v in GEM_TYPE_TO_ID.items()}

SUBOPT_TO_ID = {
    "attack": 0,  # 공격력
    "additional_damage": 1,  # 추가피해
    "boss_damage": 2,  # 보스피해
    "ally_damage_boost": 3,  # 아군피해강화
    "stigma": 4,  # 낙인력
    "ally_attack_boost": 5,  # 아군공격강화
}
SUBOPT_ID_TO_NAME = {v: k for k, v in SUBOPT_TO_ID.items()}

GEM_ALLOWED_SUBOPTS = {
    GEM_TYPE_TO_ID["stable"]: (
        SUBOPT_TO_ID["attack"],
        SUBOPT_TO_ID["additional_damage"],
        SUBOPT_TO_ID["ally_damage_boost"],
        SUBOPT_TO_ID["stigma"],
    ),
    GEM_TYPE_TO_ID["solid"]: (
        SUBOPT_TO_ID["attack"],
        SUBOPT_TO_ID["boss_damage"],
        SUBOPT_TO_ID["ally_damage_boost"],
        SUBOPT_TO_ID["ally_attack_boost"],
    ),
    GEM_TYPE_TO_ID["immutable"]: (
        SUBOPT_TO_ID["additional_damage"],
        SUBOPT_TO_ID["boss_damage"],
        SUBOPT_TO_ID["stigma"],
        SUBOPT_TO_ID["ally_attack_boost"],
    ),
}

ROLE_IMPORTANCE = {
    ROLE_TO_ID["dealer"]: {
        SUBOPT_TO_ID["attack"]: 1.0,
        SUBOPT_TO_ID["additional_damage"]: 2.0,
        SUBOPT_TO_ID["boss_damage"]: 3.0,
        SUBOPT_TO_ID["ally_damage_boost"]: 0.0,
        SUBOPT_TO_ID["stigma"]: 0.0,
        SUBOPT_TO_ID["ally_attack_boost"]: 0.0,
    },
    ROLE_TO_ID["support"]: {
        SUBOPT_TO_ID["attack"]: 0.0,
        SUBOPT_TO_ID["additional_damage"]: 0.0,
        SUBOPT_TO_ID["boss_damage"]: 0.0,
        SUBOPT_TO_ID["ally_damage_boost"]: 1.0,
        SUBOPT_TO_ID["stigma"]: 2.0,
        SUBOPT_TO_ID["ally_attack_boost"]: 3.0,
    },
}


class ArcGridGemRoleEnv(gym.Env):
    """
    Role/GemType-aware gem environment.

    Key differences from the legacy env:
    - role (dealer/support), gem_type (stable/solid/immutable), effect kind(1/2) are explicit state vars.
    - effect1/effect2 kinds never duplicate.
    - change_effect1/2 actually changes suboption kind (uniform random among allowed remaining kinds), level preserved.
    - reward keeps strict priority:
      1) primary goal milestone (willpower>=4 and points>=4) with large bonus
      2) role-specific suboption quality
      3) overall stat/suboption level is still always valuable
    """

    ACTION_PROCESS = 0
    ACTION_REROLL = 1
    ACTION_STOP = 2

    def __init__(
        self,
        seed: Optional[int] = None,
        gamma: float = 0.99,
        shaping: bool = True,
        fixed_role: Optional[str] = None,
        fixed_gem_type: Optional[str] = None,
        reward_primary: float = 50.0,
        reward_primary_goal_bonus: float = 300.0,
        reward_primary_overcap_scale: float = 1.0,
        reward_sub_total: float = 2.0,
        reward_role_bonus: float = 1.0,
        reward_reroll_quality: float = 1.0,
        reward_reroll_quality_endgame_multiplier: float = 1.0,
        reward_fail_unused_reroll_penalty: float = 0.0,
        reward_stop_counterfactual_coef: float = 1.0,
        stop_counterfactual_reroll_samples: int = 8,
        endgame_injection_prob: float = 0.0,
        endgame_attempts_left_min: int = 1,
        endgame_attempts_left_max: int = 2,
        endgame_reroll_bias: float = 0.7,
        endgame_reroll_trigger_attempts: int = 3,
        max_decision_steps: int = 64,
    ) -> None:
        super().__init__()

        self.gamma = float(gamma)
        self.shaping = bool(shaping)

        self.reward_primary = float(reward_primary)
        self.reward_primary_goal_bonus = float(reward_primary_goal_bonus)
        # Scale for primary stat gains above the 4/4 target (1.0 keeps legacy behavior).
        self.reward_primary_overcap_scale = float(max(0.0, min(1.0, reward_primary_overcap_scale)))
        self.reward_sub_total = float(reward_sub_total)
        self.reward_role_bonus = float(reward_role_bonus)
        self.reward_reroll_quality = float(reward_reroll_quality)
        # Backward-compatible arg; no longer tied to endgame-only scaling.
        self.reward_reroll_quality_endgame_multiplier = max(0.0, float(reward_reroll_quality_endgame_multiplier))
        self.reward_fail_unused_reroll_penalty = max(0.0, float(reward_fail_unused_reroll_penalty))
        self.reward_stop_counterfactual_coef = max(0.0, float(reward_stop_counterfactual_coef))
        self.stop_counterfactual_reroll_samples = max(1, int(stop_counterfactual_reroll_samples))
        self.endgame_injection_prob = float(max(0.0, min(1.0, float(endgame_injection_prob))))
        self.endgame_attempts_left_min = max(1, int(endgame_attempts_left_min))
        self.endgame_attempts_left_max = max(1, int(endgame_attempts_left_max))
        if self.endgame_attempts_left_max < self.endgame_attempts_left_min:
            self.endgame_attempts_left_max = self.endgame_attempts_left_min
        self.endgame_reroll_bias = float(max(0.0, min(1.0, float(endgame_reroll_bias))))
        self.endgame_reroll_trigger_attempts = max(1, int(endgame_reroll_trigger_attempts))
        self.max_decision_steps = max(1, int(max_decision_steps))

        self.fixed_role_id = self._parse_role_id(fixed_role) if fixed_role is not None else None
        self.fixed_gem_type_id = self._parse_gem_type_id(fixed_gem_type) if fixed_gem_type is not None else None

        self.variant_settings = [
            {"max_attempts": 7, "initial_rerolls": 1},
            {"max_attempts": 9, "initial_rerolls": 2},
        ]

        self.rng = np.random.default_rng(seed)
        self.action_space = spaces.Discrete(3)

        # base:
        # [w,p,e1_lvl,e2_lvl,attemptsLeft,rerolls,gold_state] = 7
        # + role onehot(2) + gem_type onehot(3)
        # + effect1_kind onehot(6) + effect2_kind onehot(6)
        # => 24
        # option blocks: 4 * (onehot(9) + value(1)) = 40
        # total = 64
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(64,), dtype=np.float32)

        self.max_attempts = 9
        self.initial_rerolls = 2

        self.processing_options = self._build_processing_options()

        self.state: Dict[str, int] = {}
        self.current_options: List[ProcessingOption] = []
        self.terminated = False
        self.truncated = False
        self.first_process_done = False
        self.decision_steps = 0

    @staticmethod
    def _parse_role_id(role: str) -> int:
        s = str(role).strip().lower()
        if s not in ROLE_TO_ID:
            raise ValueError(f"unknown role: {role!r}; expected one of {sorted(ROLE_TO_ID.keys())}")
        return int(ROLE_TO_ID[s])

    @staticmethod
    def _parse_gem_type_id(gem_type: str) -> int:
        s = str(gem_type).strip().lower()
        if s not in GEM_TYPE_TO_ID:
            raise ValueError(f"unknown gem_type: {gem_type!r}; expected one of {sorted(GEM_TYPE_TO_ID.keys())}")
        return int(GEM_TYPE_TO_ID[s])

    def _sample_role_id(self) -> int:
        if self.fixed_role_id is not None:
            return int(self.fixed_role_id)
        return int(self.rng.integers(0, len(ROLE_TO_ID)))

    def _sample_gem_type_id(self) -> int:
        if self.fixed_gem_type_id is not None:
            return int(self.fixed_gem_type_id)
        return int(self.rng.integers(0, len(GEM_TYPE_TO_ID)))

    def _allowed_subopts(self, gem_type_id: int) -> Tuple[int, ...]:
        return tuple(GEM_ALLOWED_SUBOPTS[int(gem_type_id)])

    def _sample_distinct_kinds(self, allowed: Sequence[int]) -> Tuple[int, int]:
        allowed = list(allowed)
        if len(allowed) < 2:
            raise ValueError("allowed suboption set must contain at least 2 entries")
        picks = list(self.rng.choice(allowed, size=2, replace=False))
        return int(picks[0]), int(picks[1])

    def _has_change_candidates(self, s: Dict[str, int], slot: int) -> bool:
        gem_type_id = int(s["gem_type_id"])
        allowed = self._allowed_subopts(gem_type_id)
        if slot == 1:
            cur = int(s["effect1_kind"])
            other = int(s["effect2_kind"])
        else:
            cur = int(s["effect2_kind"])
            other = int(s["effect1_kind"])
        candidates = [k for k in allowed if k != cur and k != other]
        return len(candidates) > 0

    def _change_effect_kind(self, slot: int) -> None:
        s = self.state
        gem_type_id = int(s["gem_type_id"])
        allowed = self._allowed_subopts(gem_type_id)
        if slot == 1:
            cur_key, other_key = "effect1_kind", "effect2_kind"
        else:
            cur_key, other_key = "effect2_kind", "effect1_kind"
        cur = int(s[cur_key])
        other = int(s[other_key])
        candidates = [k for k in allowed if k != cur and k != other]
        if not candidates:
            return
        s[cur_key] = int(self.rng.choice(candidates))

    def _build_processing_options(self) -> List[ProcessingOption]:
        options: List[ProcessingOption] = []

        def add(weight: float, effect: Dict[str, int], cond: Callable[[Dict[str, int]], bool], tag: str) -> None:
            options.append(ProcessingOption(float(weight), effect, cond, tag))

        # willpower
        add(11.65, {"willpower": 1}, lambda s: s["willpower"] >= 5, "willpower")
        add(4.40, {"willpower": 2}, lambda s: s["willpower"] >= 4, "willpower")
        add(1.75, {"willpower": 3}, lambda s: s["willpower"] >= 3, "willpower")
        add(0.45, {"willpower": 4}, lambda s: s["willpower"] >= 2, "willpower")
        add(3.00, {"willpower": -1}, lambda s: s["willpower"] <= 1, "willpower")

        # points
        add(11.65, {"points": 1}, lambda s: s["points"] >= 5, "points")
        add(4.40, {"points": 2}, lambda s: s["points"] >= 4, "points")
        add(1.75, {"points": 3}, lambda s: s["points"] >= 3, "points")
        add(0.45, {"points": 4}, lambda s: s["points"] >= 2, "points")
        add(3.00, {"points": -1}, lambda s: s["points"] <= 1, "points")

        # effect1 level
        add(11.65, {"effect1_level": 1}, lambda s: s["effect1_level"] >= 5, "effect1_level")
        add(4.40, {"effect1_level": 2}, lambda s: s["effect1_level"] >= 4, "effect1_level")
        add(1.75, {"effect1_level": 3}, lambda s: s["effect1_level"] >= 3, "effect1_level")
        add(0.45, {"effect1_level": 4}, lambda s: s["effect1_level"] >= 2, "effect1_level")
        add(3.00, {"effect1_level": -1}, lambda s: s["effect1_level"] <= 1, "effect1_level")

        # effect2 level
        add(11.65, {"effect2_level": 1}, lambda s: s["effect2_level"] >= 5, "effect2_level")
        add(4.40, {"effect2_level": 2}, lambda s: s["effect2_level"] >= 4, "effect2_level")
        add(1.75, {"effect2_level": 3}, lambda s: s["effect2_level"] >= 3, "effect2_level")
        add(0.45, {"effect2_level": 4}, lambda s: s["effect2_level"] >= 2, "effect2_level")
        add(3.00, {"effect2_level": -1}, lambda s: s["effect2_level"] <= 1, "effect2_level")

        # effect kind changes (now actually functional)
        add(3.25, {}, lambda s: not self._has_change_candidates(s, 1), "change_effect1")
        add(3.25, {}, lambda s: not self._has_change_candidates(s, 2), "change_effect2")
        add(1.75, {}, lambda _s: False, "noop_keep")

        # gold state
        add(1.75, {"gold_state": +1}, lambda s: s["attemptsLeft"] <= 1 or s["gold_state"] >= 2, "gold_state")
        add(1.75, {"gold_state": -1}, lambda s: s["attemptsLeft"] <= 1 or s["gold_state"] <= 0, "gold_state")

        # rerolls
        add(2.50, {"rerolls": 1}, lambda s: s["attemptsLeft"] <= 1, "rerolls")
        add(0.75, {"rerolls": 2}, lambda s: s["attemptsLeft"] <= 1, "rerolls")
        return options

    def action_masks(self) -> List[bool]:
        if self.terminated or self.truncated:
            return [False, False, False]
        attempts = int(self.state["attemptsLeft"])
        rerolls = int(self.state["rerolls"])
        return [
            attempts > 0,
            rerolls > 0 and self.first_process_done,
            self.first_process_done,
        ]

    def _generate_options(self) -> List[ProcessingOption]:
        available = [o for o in self.processing_options if not o.exclude_condition(self.state)]
        opts = weighted_sample_without_replacement(available, 4, self.rng)

        def opt_type_id(o: ProcessingOption) -> int:
            if o.effect:
                k = next(iter(o.effect.keys()))
                return int(OPTION_TYPE_TO_ID.get(k, 999))
            return int(OPTION_TYPE_TO_ID.get(o.tag, 999))

        opts.sort(key=opt_type_id)
        return opts

    def _role_weight(self, role_id: int, subopt_id: int) -> float:
        return float(ROLE_IMPORTANCE.get(int(role_id), {}).get(int(subopt_id), 0.0))

    @staticmethod
    def _primary_goal_hit(s: Dict[str, int]) -> bool:
        return int(s["willpower"]) >= 4 and int(s["points"]) >= 4

    def _primary_progress_score(self, s: Dict[str, int]) -> float:
        # 4/4 is the primary milestone. Extra stats above 4 still matter,
        # but are discounted to avoid drowning out suboption quality learning.
        wp = float(int(s["willpower"]))
        pt = float(int(s["points"]))
        base = min(wp, 4.0) + min(pt, 4.0)
        over = max(0.0, wp - 4.0) + max(0.0, pt - 4.0)
        return float(self.reward_primary * (base + (self.reward_primary_overcap_scale * over)))

    def _suboption_components(self, s: Dict[str, int]) -> tuple[float, float]:
        e1_lvl = float(s["effect1_level"])
        e2_lvl = float(s["effect2_level"])
        role_id = int(s["role_id"])
        e1_kind = int(s["effect1_kind"])
        e2_kind = int(s["effect2_kind"])

        # Residual value by total level: always meaningful.
        sub_total_value = self.reward_sub_total * (e1_lvl + e2_lvl)
        # 2nd priority: role-specific preference.
        role_bonus = self.reward_role_bonus * (
            self._role_weight(role_id, e1_kind) * e1_lvl + self._role_weight(role_id, e2_kind) * e2_lvl
        )
        return float(sub_total_value), float(role_bonus)

    def _potential(self, s: Dict[str, int]) -> float:
        primary = self._primary_progress_score(s)
        primary_goal_bonus = self.reward_primary_goal_bonus if self._primary_goal_hit(s) else 0.0
        sub_total_value, role_bonus = self._suboption_components(s)
        secondary = float(sub_total_value + role_bonus)
        return float(primary + primary_goal_bonus + secondary)

    def _simulated_process_delta(self, s: Dict[str, int], opt: ProcessingOption) -> float:
        base = self._potential(s)
        s2 = dict(s)
        if opt.effect:
            for k, v in opt.effect.items():
                s2[k] = int(s2.get(k, 0)) + int(v)
        elif opt.tag == "change_effect1":
            allowed = self._allowed_subopts(int(s2["gem_type_id"]))
            cur = int(s2["effect1_kind"])
            other = int(s2["effect2_kind"])
            candidates = [k for k in allowed if k != cur and k != other]
            if candidates:
                lvl = float(s2["effect1_level"])
                role_id = int(s2["role_id"])
                cur_w = self._role_weight(role_id, cur)
                mean_new_w = float(np.mean([self._role_weight(role_id, c) for c in candidates]))
                cur_bonus = self.reward_role_bonus * cur_w * lvl
                new_bonus = self.reward_role_bonus * mean_new_w * lvl
                return float(new_bonus - cur_bonus)
        elif opt.tag == "change_effect2":
            allowed = self._allowed_subopts(int(s2["gem_type_id"]))
            cur = int(s2["effect2_kind"])
            other = int(s2["effect1_kind"])
            candidates = [k for k in allowed if k != cur and k != other]
            if candidates:
                lvl = float(s2["effect2_level"])
                role_id = int(s2["role_id"])
                cur_w = self._role_weight(role_id, cur)
                mean_new_w = float(np.mean([self._role_weight(role_id, c) for c in candidates]))
                cur_bonus = self.reward_role_bonus * cur_w * lvl
                new_bonus = self.reward_role_bonus * mean_new_w * lvl
                return float(new_bonus - cur_bonus)

        for k in ("willpower", "points", "effect1_level", "effect2_level"):
            s2[k] = clamp_1_5(int(s2.get(k, 1)))
        s2["gold_state"] = max(0, min(2, int(s2.get("gold_state", 1))))
        s2["rerolls"] = max(0, int(s2.get("rerolls", 0)))
        return float(self._potential(s2) - base)

    def _option_set_quality(self, s: Dict[str, int], opts: Sequence[ProcessingOption]) -> float:
        if not opts:
            return 0.0
        deltas = [self._simulated_process_delta(s, opt) for opt in opts]
        return float(np.mean(deltas))

    def _estimate_expected_option_quality(self, s: Dict[str, int], *, n_samples: int) -> float:
        """
        Estimate E[quality(new_option_set)] under current state distribution.
        Uses temporary RNG/state snapshots and restores them after sampling.
        """
        n = max(1, int(n_samples))
        rng_state = copy.deepcopy(self.rng.bit_generator.state)
        state_backup = self.state
        opts_backup = self.current_options
        try:
            self.state = dict(s)
            vals: List[float] = []
            for _ in range(n):
                sampled_opts = self._generate_options()
                vals.append(float(self._option_set_quality(self.state, sampled_opts)))
            return float(np.mean(vals)) if vals else 0.0
        finally:
            self.state = state_backup
            self.current_options = opts_backup
            self.rng.bit_generator.state = rng_state

    def _stop_counterfactual_penalty(self, s: Dict[str, int]) -> tuple[float, float, float]:
        """
        Penalize stop only when at least one valid continue action has higher
        immediate expected value than stopping (which has 0 delta by definition).
        Returns (penalty, q_process, q_reroll).
        """
        q_process = float(self._option_set_quality(s, self.current_options))
        q_reroll = 0.0

        can_reroll = bool(int(s.get("rerolls", 0)) > 0 and self.first_process_done)
        if can_reroll:
            q_now = q_process
            q_after = self._estimate_expected_option_quality(
                s,
                n_samples=int(self.stop_counterfactual_reroll_samples),
            )
            q_reroll = float(self.reward_reroll_quality * max(0.0, q_after - q_now))

        best_continue = max(0.0, q_process, q_reroll)
        penalty = float(self.reward_stop_counterfactual_coef * best_continue)
        return penalty, q_process, q_reroll

    def _inject_endgame_start_if_enabled(self) -> None:
        """
        Optional curriculum helper: after a fresh reset, run a short random
        prefix to generate late-game states more frequently.
        """
        if self.endgame_injection_prob <= 0.0:
            return
        if float(self.rng.random()) >= self.endgame_injection_prob:
            return

        target_min = max(1, int(self.endgame_attempts_left_min))
        target_max = max(target_min, int(self.endgame_attempts_left_max))
        target_max = min(target_max, max(1, int(self.max_attempts) - 1))
        target_attempts_left = int(self.rng.integers(target_min, target_max + 1))

        guard = 0
        while int(self.state.get("attemptsLeft", 0)) > target_attempts_left and guard < 128:
            guard += 1
            masks = self.action_masks()
            if not masks[self.ACTION_PROCESS]:
                break

            attempts_now = int(self.state.get("attemptsLeft", 0))
            choose_reroll = bool(
                masks[self.ACTION_REROLL]
                and attempts_now <= int(self.endgame_reroll_trigger_attempts)
                and float(self.rng.random()) < float(self.endgame_reroll_bias)
            )
            action = self.ACTION_REROLL if choose_reroll else self.ACTION_PROCESS
            _obs, _reward, term, trunc, _info = self.step(int(action))
            if term or trunc:
                break

        # Burn-in is only for start-state generation; clear control flags.
        if self.terminated or self.truncated:
            self.terminated = False
            self.truncated = False
        self.decision_steps = 0

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        variant = self.rng.choice(self.variant_settings)
        self.max_attempts = int(variant["max_attempts"])
        self.initial_rerolls = int(variant["initial_rerolls"])

        role_id = self._sample_role_id()
        gem_type_id = self._sample_gem_type_id()
        allowed = self._allowed_subopts(gem_type_id)
        e1_kind, e2_kind = self._sample_distinct_kinds(allowed)

        self.state = {
            "willpower": 1,
            "points": 1,
            "effect1_level": 1,
            "effect2_level": 1,
            "attemptsLeft": self.max_attempts,
            "rerolls": self.initial_rerolls,
            "gold_state": 1,
            "role_id": int(role_id),
            "gem_type_id": int(gem_type_id),
            "effect1_kind": int(e1_kind),
            "effect2_kind": int(e2_kind),
        }

        self.first_process_done = False
        self.terminated = False
        self.truncated = False
        self.decision_steps = 0
        self.current_options = self._generate_options()

        # Stage-aware curriculum: expose more endgame states during training.
        self._inject_endgame_start_if_enabled()
        return self._get_obs(), {}

    def step(self, action: int):
        phi_before = self._potential(self.state)
        reward = 0.0
        # NOTE: This info dict is used by training and also by the HumanData UI.
        # Keep keys stable; values may include ints/bools for step metadata.
        info: Dict[str, Any] = {}
        self.decision_steps += 1
        reroll_quality_gain = 0.0
        attempts_before = int(self.state.get("attemptsLeft", 0))
        rerolls_before = int(self.state.get("rerolls", 0))

        if int(action) == self.ACTION_PROCESS:
            self.first_process_done = True
            chosen = self.rng.choice(self.current_options)
            try:
                chosen_idx = int(list(self.current_options).index(chosen))
            except ValueError:
                chosen_idx = -1
            info["step/chosen_option_idx"] = int(chosen_idx)
            info["step/chosen_option_tag"] = str(getattr(chosen, "tag", ""))
            if getattr(chosen, "effect", None):
                try:
                    k, v = list(chosen.effect.items())[0]
                    info["step/chosen_effect_key"] = str(k)
                    info["step/chosen_effect_value"] = int(v)
                except Exception:
                    pass

            if chosen.effect:
                for k, v in chosen.effect.items():
                    self.state[k] = int(self.state.get(k, 0)) + int(v)
            elif chosen.tag == "change_effect1":
                self._change_effect_kind(slot=1)
            elif chosen.tag == "change_effect2":
                self._change_effect_kind(slot=2)

            for k in ("willpower", "points", "effect1_level", "effect2_level"):
                self.state[k] = clamp_1_5(self.state[k])

            self.state["gold_state"] = max(0, min(2, int(self.state["gold_state"])))
            self.state["rerolls"] = max(0, int(self.state["rerolls"]))

            self.state["attemptsLeft"] = int(self.state["attemptsLeft"]) - 1
            if int(self.state["attemptsLeft"]) <= 0:
                self.terminated = True
            else:
                self.current_options = self._generate_options()

        elif int(action) == self.ACTION_REROLL:
            q_before = self._option_set_quality(self.state, self.current_options)
            self.state["rerolls"] = max(0, int(self.state["rerolls"]) - 1)
            self.current_options = self._generate_options()
            q_after = self._option_set_quality(self.state, self.current_options)
            reroll_quality_gain = float(q_after - q_before)

        elif int(action) == self.ACTION_STOP:
            self.terminated = True

        phi_after = self._potential(self.state)

        if self.shaping:
            if not self.terminated:
                reward = (self.gamma * phi_after) - phi_before
            else:
                reward = phi_after
        else:
            reward = phi_after if self.terminated else 0.0

        if self.shaping and int(action) == self.ACTION_REROLL:
            reward += self.reward_reroll_quality * float(self.reward_reroll_quality_endgame_multiplier) * float(
                reroll_quality_gain
            )

        # Extra learning signal:
        # - discourage stop only when continuing has a better expected immediate value.
        # - optional penalty for ending with unused rerolls on failed primary progression.
        if self.shaping:
            if int(action) == self.ACTION_STOP and attempts_before > 0 and self.reward_stop_counterfactual_coef > 0.0:
                penalty, q_process, q_reroll = self._stop_counterfactual_penalty(self.state)
                reward -= float(penalty)
                info["rewards/stop_counterfactual_penalty"] = float(penalty)
                info["rewards/stop_counterfactual_q_process"] = float(q_process)
                info["rewards/stop_counterfactual_q_reroll"] = float(q_reroll)

            primary_ok = self._primary_goal_hit(self.state)

            if (
                self.terminated
                and int(self.state.get("attemptsLeft", 0)) <= 0
                and not primary_ok
                and int(self.state.get("rerolls", 0)) > 0
            ):
                penalty = self.reward_fail_unused_reroll_penalty * float(int(self.state.get("rerolls", 0)))
                reward -= float(penalty)

        if (not self.terminated) and (not self.truncated) and self.decision_steps >= self.max_decision_steps:
            self.truncated = True

        if self.terminated:
            role_id = int(self.state["role_id"])
            gem_type_id = int(self.state["gem_type_id"])
            e1_kind = int(self.state["effect1_kind"])
            e2_kind = int(self.state["effect2_kind"])
            sub_total_value, role_bonus = self._suboption_components(self.state)
            term_info: Dict[str, Any] = {
                "rewards/phi_final": float(phi_after),
                "rewards/primary_progress_component": float(self._primary_progress_score(self.state)),
                "rewards/primary_goal_bonus": float(
                    self.reward_primary_goal_bonus if self._primary_goal_hit(self.state) else 0.0
                ),
                "rewards/sub_total_component": float(sub_total_value),
                "rewards/role_component": float(role_bonus),
                "rewards/primary_goal_hit": float(1.0 if self._primary_goal_hit(self.state) else 0.0),
                "rewards/stop_counterfactual_coef": float(self.reward_stop_counterfactual_coef),
                "state/willpower": int(self.state["willpower"]),
                "state/points": int(self.state["points"]),
                "state/effect1_level": int(self.state["effect1_level"]),
                "state/effect2_level": int(self.state["effect2_level"]),
                "state/gold_state": int(self.state["gold_state"]),
                "state/role_id": int(role_id),
                "state/gem_type_id": int(gem_type_id),
                "state/effect1_kind_id": int(e1_kind),
                "state/effect2_kind_id": int(e2_kind),
                "state/process_count": int(self.max_attempts - int(self.state["attemptsLeft"])),
                "state/rerolls_used": int(self.initial_rerolls - int(self.state["rerolls"])),
            }
            info.update(term_info)
        elif self.truncated:
            trunc_info: Dict[str, Any] = {
                "state/willpower": int(self.state["willpower"]),
                "state/points": int(self.state["points"]),
                "state/effect1_level": int(self.state["effect1_level"]),
                "state/effect2_level": int(self.state["effect2_level"]),
                "state/gold_state": int(self.state["gold_state"]),
                "state/role_id": int(self.state["role_id"]),
                "state/gem_type_id": int(self.state["gem_type_id"]),
                "state/effect1_kind_id": int(self.state["effect1_kind"]),
                "state/effect2_kind_id": int(self.state["effect2_kind"]),
                "state/process_count": int(self.max_attempts - int(self.state["attemptsLeft"])),
                "state/rerolls_used": int(self.initial_rerolls - int(self.state["rerolls"])),
                "state/truncated_step_cap": int(self.max_decision_steps),
            }
            info.update(trunc_info)
        return self._get_obs(), float(reward), self.terminated, self.truncated, info

    def reset_from_state(self, state: Dict[str, int]):
        self.reset()
        self.state = {k: int(v) for k, v in state.items()}
        self.state["willpower"] = clamp_1_5(self.state.get("willpower", 1))
        self.state["points"] = clamp_1_5(self.state.get("points", 1))
        self.state["effect1_level"] = clamp_1_5(self.state.get("effect1_level", 1))
        self.state["effect2_level"] = clamp_1_5(self.state.get("effect2_level", 1))
        self.state["attemptsLeft"] = max(0, int(self.state.get("attemptsLeft", self.max_attempts)))
        self.state["rerolls"] = max(0, int(self.state.get("rerolls", self.initial_rerolls)))
        self.state["gold_state"] = max(0, min(2, int(self.state.get("gold_state", 1))))
        self.state["role_id"] = int(self.state.get("role_id", self._sample_role_id()))
        self.state["gem_type_id"] = int(self.state.get("gem_type_id", self._sample_gem_type_id()))
        allowed = self._allowed_subopts(self.state["gem_type_id"])
        e1_kind = int(self.state.get("effect1_kind", allowed[0]))
        e2_kind = int(self.state.get("effect2_kind", allowed[1]))
        if e1_kind == e2_kind:
            candidates = [k for k in allowed if k != e1_kind]
            if candidates:
                e2_kind = int(self.rng.choice(candidates))
        self.state["effect1_kind"] = int(e1_kind)
        self.state["effect2_kind"] = int(e2_kind)

        self.terminated = False
        self.truncated = False
        self.decision_steps = 0
        self.first_process_done = int(self.state["attemptsLeft"]) < int(self.max_attempts)
        self.current_options = self._generate_options()
        return self._get_obs()

    @staticmethod
    def _one_hot(idx: int, size: int) -> np.ndarray:
        v = np.zeros(size, dtype=np.float32)
        if 0 <= int(idx) < size:
            v[int(idx)] = 1.0
        return v

    def _get_obs(self) -> np.ndarray:
        s = self.state
        base = np.concatenate(
            [
                np.array(
                    [
                        s["willpower"],
                        s["points"],
                        s["effect1_level"],
                        s["effect2_level"],
                        s["attemptsLeft"],
                        s["rerolls"],
                        s["gold_state"],
                    ],
                    dtype=np.float32,
                ),
                self._one_hot(int(s["role_id"]), len(ROLE_TO_ID)),
                self._one_hot(int(s["gem_type_id"]), len(GEM_TYPE_TO_ID)),
                self._one_hot(int(s["effect1_kind"]), len(SUBOPT_TO_ID)),
                self._one_hot(int(s["effect2_kind"]), len(SUBOPT_TO_ID)),
            ],
            axis=0,
        )
        opt_vecs = np.concatenate([encode_option_onehot(o) for o in self.current_options], axis=0)
        obs = np.concatenate([base, opt_vecs], axis=0)
        return obs.astype(np.float32)
