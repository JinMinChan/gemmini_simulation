from __future__ import annotations

import hashlib
import json
import os
import secrets
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from gemmini_simul.env.gem_rl_role_env import (
    ArcGridGemRoleEnv,
    GEM_TYPE_ID_TO_NAME,
    ROLE_ID_TO_NAME,
    SUBOPT_ID_TO_NAME,
)

try:
    from sb3_contrib import MaskablePPO
except Exception:  # pragma: no cover
    MaskablePPO = None  # type: ignore


# Project layout
PKG_DIR = Path(__file__).resolve().parent
ROOT_DIR = PKG_DIR.parent
STATIC_DIR = PKG_DIR / "static"
RECORDS_DIR = ROOT_DIR / "records"
MODELS_DIR = ROOT_DIR / "models"
RECORDS_DIR.mkdir(parents=True, exist_ok=True)


ROLE_NAME_KO = {"dealer": "딜러", "support": "서폿"}
ROLE_COLOR = {"dealer": "red", "support": "green"}

GEM_TYPE_KO = {"stable": "안정", "solid": "견고", "immutable": "불변"}

SUBOPT_KO = {
    "attack": "공격력",
    "additional_damage": "추가피해",
    "boss_damage": "보스피해",
    "ally_damage_boost": "아군피해강화",
    "stigma": "낙인력",
    "ally_attack_boost": "아군공격강화",
}

GRADE_COLOR = {"rare": "blue", "heroic": "purple"}
GRADE_NAME_KO = {"rare": "희귀", "heroic": "영웅"}

ACTION_TO_ID = {"process": 0, "reroll": 1, "stop": 2}
ID_TO_ACTION = {v: k for k, v in ACTION_TO_ID.items()}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _client_ip(request: Request) -> str:
    # Prefer proxy header if present.
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _ip_hash6(ip: str) -> str:
    return hashlib.sha256(str(ip).encode("utf-8")).hexdigest()[:6]


def _default_model_path() -> Optional[Path]:
    # The repo ships with a role-aware policy under ./models/best_model.zip
    p = MODELS_DIR / "best_model.zip"
    return p if p.exists() else None


class _AiPolicy:
    def __init__(self) -> None:
        self._mode = "random"
        self._model = None

        raw = os.getenv("GEMMINI_SIMUL_MODEL", "").strip()
        model_path = Path(raw) if raw else _default_model_path()
        if not model_path:
            print("[simul] no model found; using random AI")
            return

        if MaskablePPO is None:
            print("[simul] sb3_contrib/torch not available; using random AI")
            return

        try:
            self._model = MaskablePPO.load(str(model_path), device="auto")
        except Exception as e:
            print(f"[simul] failed to load model: {type(e).__name__}: {e}; using random AI")
            self._model = None
            return

        self._mode = "model"
        print(f"[simul] AI policy loaded: {model_path}")

    def suggest(self, env: ArcGridGemRoleEnv) -> str:
        masks = env.action_masks()
        if not any(masks):
            return "stop"

        if self._mode == "model" and self._model is not None:
            obs = env._get_obs()  # noqa: SLF001
            action, _ = self._model.predict(obs, action_masks=np.array(masks, dtype=bool), deterministic=True)
            return ID_TO_ACTION.get(int(action), "process")

        valid = [i for i, ok in enumerate(masks) if ok]
        if not valid:
            return "stop"
        return ID_TO_ACTION[int(secrets.choice(valid))]


_AI = _AiPolicy()


def _grade_from_env(env: ArcGridGemRoleEnv) -> str:
    # Map env variant to rarity for UI. (7/1 -> rare, 9/2 -> heroic)
    return "rare" if int(env.max_attempts) <= 7 else "heroic"


def _state_for_ui(env: ArcGridGemRoleEnv) -> Dict[str, Any]:
    s = dict(env.state)
    role = ROLE_ID_TO_NAME.get(int(s.get("role_id", 0)), "dealer")
    gem_type = GEM_TYPE_ID_TO_NAME.get(int(s.get("gem_type_id", 0)), "stable")
    e1 = SUBOPT_ID_TO_NAME.get(int(s.get("effect1_kind", 0)), "attack")
    e2 = SUBOPT_ID_TO_NAME.get(int(s.get("effect2_kind", 0)), "additional_damage")

    grade = _grade_from_env(env)

    return {
        "raw": {
            "willpower": int(s.get("willpower", 1)),
            "points": int(s.get("points", 1)),
            "effect1_level": int(s.get("effect1_level", 1)),
            "effect2_level": int(s.get("effect2_level", 1)),
            "attemptsLeft": int(s.get("attemptsLeft", 0)),
            "rerolls": int(s.get("rerolls", 0)),
            "gold_state": int(s.get("gold_state", 1)),
        },
        "meta": {
            "role": role,
            "role_ko": ROLE_NAME_KO.get(role, role),
            "role_color": ROLE_COLOR.get(role, "red"),
            "grade": grade,
            "grade_ko": GRADE_NAME_KO.get(grade, grade),
            "grade_color": GRADE_COLOR.get(grade, "blue"),
            "gem_type": gem_type,
            "gem_type_ko": GEM_TYPE_KO.get(gem_type, gem_type),
            "effect1_kind": e1,
            "effect1_kind_ko": SUBOPT_KO.get(e1, e1),
            "effect2_kind": e2,
            "effect2_kind_ko": SUBOPT_KO.get(e2, e2),
            "max_attempts": int(env.max_attempts),
            "initial_rerolls": int(env.initial_rerolls),
        },
    }


def _serialize_option(opt) -> Dict[str, Any]:
    # ProcessingOption: effect: Dict[str,int] or tag like change_effect1
    if getattr(opt, "effect", None):
        k, v = list(opt.effect.items())[0]
        k_ko = {
            "willpower": "의지",
            "points": "포인트",
            "effect1_level": "레벨",
            "effect2_level": "레벨",
            "gold_state": "골드 상태",
            "rerolls": "리롤",
        }.get(k, k)
        sign = "+" if int(v) >= 0 else ""
        label = f"{k_ko} {sign}{int(v)}"
        return {"kind": "effect", "key": k, "value": int(v), "label": label}

    tag = str(getattr(opt, "tag", "noop_keep"))
    label = {
        "change_effect1": "옵션1 변경",
        "change_effect2": "옵션2 변경",
        "noop_keep": "유지",
    }.get(tag, tag)
    return {"kind": "tag", "tag": tag, "label": label}


def _env_payload(env: ArcGridGemRoleEnv) -> Dict[str, Any]:
    done = bool(env.terminated or env.truncated)
    return {
        "done": done,
        "terminated": bool(env.terminated),
        "truncated": bool(env.truncated),
        "action_masks": env.action_masks(),
        "state": _state_for_ui(env),
        "options": [_serialize_option(o) for o in list(env.current_options)],
        "ai_suggested_action": _AI.suggest(env) if not done else None,
    }


@dataclass
class _Game:
    game_id: str
    seed: int
    created_at: str
    client_ip_hash6: str
    user_agent: str
    ai_env: ArcGridGemRoleEnv
    human_env: ArcGridGemRoleEnv
    initial_ai: Dict[str, Any]
    initial_human: Dict[str, Any]
    steps: List[Dict[str, Any]] = field(default_factory=list)
    saved_path: Optional[str] = None


_GAMES: Dict[str, _Game] = {}
_GAMES_LOCK = threading.Lock()


class NewGameResponse(BaseModel):
    game_id: str
    seed: int
    created_at: str
    ai: Dict[str, Any]
    human: Dict[str, Any]


class NewGameRequest(BaseModel):
    seed: Optional[int] = None


class ActRequest(BaseModel):
    game_id: str
    action: str


class ActResponse(BaseModel):
    game_id: str
    seed: int
    created_at: str
    ai: Dict[str, Any]
    human: Dict[str, Any]
    saved_path: Optional[str] = None


app = FastAPI(title="Gemmini Simul", version="0.1.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

cors_origins = os.getenv("CORS_ORIGINS", "*")
allowed_origins = ["*"] if cors_origins == "*" else [x.strip() for x in cors_origins.split(",") if x.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


def _persist_game(game: _Game) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
    fname = f"{ts}_{game.client_ip_hash6}_{game.seed}_{game.game_id}.json"
    out = RECORDS_DIR / fname

    payload = {
        "schema": "gemmini_simul.v1",
        "game_id": game.game_id,
        "seed": int(game.seed),
        "created_at": game.created_at,
        "saved_at": _utc_now_iso(),
        "client_ip_hash6": game.client_ip_hash6,
        "user_agent": game.user_agent,
        "initial": {
            "ai": game.initial_ai,
            "human": game.initial_human,
        },
        "steps": list(game.steps),
        "final": {
            "ai": _env_payload(game.ai_env),
            "human": _env_payload(game.human_env),
        },
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(out.relative_to(ROOT_DIR))


@app.post("/api/simul/new_game", response_model=NewGameResponse)
async def new_game(request: Request, body: NewGameRequest) -> Dict[str, Any]:
    ip = _client_ip(request)
    ip_hash6 = _ip_hash6(ip)
    ua = request.headers.get("user-agent", "")

    seed = int(body.seed) if body.seed is not None else int(secrets.randbelow(2**31 - 1))
    game_id = uuid.uuid4().hex[:12]

    ai_env = ArcGridGemRoleEnv(seed=seed)
    human_env = ArcGridGemRoleEnv(seed=seed)
    ai_env.reset(seed=seed)
    human_env.reset(seed=seed)

    initial_ai = _env_payload(ai_env)
    initial_human = _env_payload(human_env)

    game = _Game(
        game_id=game_id,
        seed=seed,
        created_at=_utc_now_iso(),
        client_ip_hash6=ip_hash6,
        user_agent=ua,
        ai_env=ai_env,
        human_env=human_env,
        initial_ai=initial_ai,
        initial_human=initial_human,
    )

    with _GAMES_LOCK:
        _GAMES[game_id] = game

    return {
        "game_id": game_id,
        "seed": seed,
        "created_at": game.created_at,
        "ai": initial_ai,
        "human": initial_human,
    }


def _step_env(env: ArcGridGemRoleEnv, action_name: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if action_name not in ACTION_TO_ID:
        raise ValueError(f"unknown action: {action_name}")

    obs_before = env._get_obs()  # noqa: SLF001
    state_before = _env_payload(env)

    _obs, reward, term, trunc, info = env.step(int(ACTION_TO_ID[action_name]))

    state_after = _env_payload(env)
    step_info: Dict[str, Any] = {
        "action": action_name,
        "reward": float(reward),
        "terminated": bool(term),
        "truncated": bool(trunc),
        "info": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in dict(info).items()},
        "obs_before": [float(x) for x in np.asarray(obs_before).tolist()],
    }

    # Convenience fields for UI animations.
    if "step/chosen_option_idx" in info:
        try:
            step_info["chosen_option_idx"] = int(info.get("step/chosen_option_idx"))
        except Exception:
            pass

    return step_info, {"before": state_before, "after": state_after}


@app.post("/api/simul/act", response_model=ActResponse)
async def act(request: Request, body: ActRequest) -> Dict[str, Any]:
    action = str(body.action).strip().lower()

    with _GAMES_LOCK:
        game = _GAMES.get(body.game_id)

    if not game:
        raise HTTPException(status_code=404, detail="unknown game_id")

    now_ms = int(time.time() * 1000)

    human_step: Optional[Dict[str, Any]] = None
    last_human_step_info: Optional[Dict[str, Any]] = None
    if not (game.human_env.terminated or game.human_env.truncated):
        try:
            human_step_info, human_snap = _step_env(game.human_env, action)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        human_step = {"step": human_step_info, "snap": human_snap}
        last_human_step_info = human_step_info

    ai_step: Optional[Dict[str, Any]] = None
    last_ai_step_info: Optional[Dict[str, Any]] = None
    if not (game.ai_env.terminated or game.ai_env.truncated):
        ai_action = _AI.suggest(game.ai_env)
        ai_step_info, ai_snap = _step_env(game.ai_env, ai_action)
        ai_step = {"step": ai_step_info, "snap": ai_snap}
        last_ai_step_info = ai_step_info

    game.steps.append(
        {
            "t_ms": now_ms,
            "human": human_step,
            "ai": ai_step,
        }
    )

    # If human finished, let AI finish to completion.
    if (game.human_env.terminated or game.human_env.truncated) and not (game.ai_env.terminated or game.ai_env.truncated):
        safety = 0
        while not (game.ai_env.terminated or game.ai_env.truncated) and safety < 128:
            safety += 1
            ai_action = _AI.suggest(game.ai_env)
            ai_step_info, ai_snap = _step_env(game.ai_env, ai_action)
            last_ai_step_info = ai_step_info
            game.steps.append(
                {
                    "t_ms": int(time.time() * 1000),
                    "human": None,
                    "ai": {"step": ai_step_info, "snap": ai_snap},
                }
            )

    both_done = (game.ai_env.terminated or game.ai_env.truncated) and (game.human_env.terminated or game.human_env.truncated)

    saved_path = None
    if both_done and not game.saved_path:
        saved_path = _persist_game(game)
        game.saved_path = saved_path
        with _GAMES_LOCK:
            _GAMES.pop(game.game_id, None)

    ai_payload = _env_payload(game.ai_env)
    human_payload = _env_payload(game.human_env)
    ai_payload["last_step"] = last_ai_step_info
    human_payload["last_step"] = last_human_step_info

    return {
        "game_id": game.game_id,
        "seed": int(game.seed),
        "created_at": game.created_at,
        "ai": ai_payload,
        "human": human_payload,
        "saved_path": saved_path,
    }
