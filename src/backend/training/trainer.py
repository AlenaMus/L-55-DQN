"""Dueling DQN training loop (PRD 2 §2.4).

Cuda-only. AMP autocast(bf16) for forward, GradScaler for backward. Soft
target updates by default. Lightweight: collaborators (replay, target,
ε-schedule, action selection, checkpoint) live in their own files; this
class only orchestrates the episodes.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
import torch
from torch import nn

from src.backend.env.trading_env import TradingEnv
from src.backend.models.dueling_dqn import DuelingDQN
from src.backend.training.epsilon_schedule import EpsilonSchedule
from src.backend.training.policy import select_action
from src.backend.training.replay_buffer import ReplayBuffer
from src.backend.training.target_network import hard_update, make_target, soft_update
from src.backend.utils.config_loader import get_section
from src.backend.utils.device import amp_dtype_from_str, apply_cuda_flags, assert_cuda
from src.backend.utils.logger import get_logger

_log = get_logger("dqn.trainer")


@dataclass
class TrainResult:
    """Summary of a training run; persisted into the meta JSON."""

    episodes: int
    best_episode_return: float
    last_episode_return: float
    train_seconds: float
    seed: int
    hyperparams: dict[str, Any] = field(default_factory=dict)


class Trainer:
    """Trains a :class:`DuelingDQN` on a :class:`TradingEnv`."""

    def __init__(self, env: TradingEnv, override: dict[str, Any] | None = None) -> None:
        """Construct trainer; reads hyperparams from ``setup.json`` (override merge)."""
        assert_cuda()
        apply_cuda_flags()
        self.cfg: dict[str, Any] = dict(get_section("training"))
        if override:
            self.cfg.update(override)
        self.env = env
        self.device = torch.device(self.cfg["device"])
        self.amp = amp_dtype_from_str(get_section("model").get("amp_dtype", "bf16"))
        self._seed_all(int(self.cfg["seed"]))
        self.model = DuelingDQN(head_hidden=int(get_section("model").get("head_hidden", 128))).to(self.device)
        if get_section("model").get("compile", True):
            self._maybe_compile()
        self.target = make_target(self.model).to(self.device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=float(self.cfg["lr"]))
        self.scaler = torch.amp.GradScaler("cuda", enabled=(self.amp == torch.float16))  # type: ignore[attr-defined]
        self.buffer = ReplayBuffer(capacity=int(self.cfg["replay_capacity"]))
        self.eps = EpsilonSchedule(
            eps_start=float(self.cfg["eps_start"]), eps_end=float(self.cfg["eps_end"]),
            total_episodes=int(self.cfg["episodes"]),
            decay_fraction=float(self.cfg["eps_decay_fraction"]))
        self._gstep = 0

    def _maybe_compile(self) -> None:
        """Apply ``torch.compile`` (config ``compile_mode``, default ``"default"``).

        ``reduce-overhead`` uses CUDA graphs which break across re-trains in
        the same process (cudaErrorStreamCaptureInvalidated). We default to
        ``"default"`` and reset dynamo state before compiling.
        """
        import importlib.util
        if importlib.util.find_spec("triton") is None:
            _log.warning("triton not importable; running eager (no torch.compile)")
            return
        try:
            torch._dynamo.reset()  # type: ignore[attr-defined]
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
        mode = str(get_section("model").get("compile_mode", "default"))
        try:
            self.model = torch.compile(self.model, mode=mode)  # type: ignore[assignment]
        except Exception as exc:  # pragma: no cover
            _log.warning("torch.compile disabled: %s", exc)

    def _seed_all(self, seed: int) -> None:
        """Seed numpy, torch (cpu+cuda), and Python ``random``."""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    def _learn_step(self, batch_size: int, gamma: float) -> float:
        """Single optimization step; returns the Huber loss as a float."""
        s, a, r, ns, d = self.buffer.sample(batch_size)
        with torch.amp.autocast(device_type="cuda", dtype=self.amp):  # type: ignore[attr-defined]
            q = self.model(s).gather(1, a.unsqueeze(-1)).squeeze(-1)
            with torch.no_grad():
                tgt = self.target(ns).max(dim=-1).values
                y = r + gamma * tgt * (1.0 - d)
            loss = nn.functional.smooth_l1_loss(q, y)
        self.opt.zero_grad(set_to_none=True)
        if self.amp == torch.float16:
            self.scaler.scale(loss).backward()  # type: ignore[no-untyped-call]
            self.scaler.unscale_(self.opt)
            nn.utils.clip_grad_norm_(self.model.parameters(), float(self.cfg["grad_clip_norm"]))
            self.scaler.step(self.opt)
            self.scaler.update()
        else:
            loss.backward()  # type: ignore[no-untyped-call]
            nn.utils.clip_grad_norm_(self.model.parameters(), float(self.cfg["grad_clip_norm"]))
            self.opt.step()
        return float(loss.detach().item())

    def _maybe_update_target(self) -> None:
        """Apply target-network soft or hard update per config."""
        if self.cfg.get("target_update_mode", "soft") == "soft":
            soft_update(self.target, self.model, float(self.cfg["tau"]))
        elif self._gstep % int(self.cfg["target_hard_update_steps"]) == 0:
            hard_update(self.target, self.model)

    def fit(
        self,
        progress_cb: Optional[Callable[[int, int, float, float], None]] = None,
        cancel_cb: Optional[Callable[[], bool]] = None,
    ) -> TrainResult:
        """Run the full episode budget and return a :class:`TrainResult`.

        ``progress_cb(episode, total, last_loss, vram_mib)`` fires once per
        episode (UI status bar). ``cancel_cb()`` returning True between
        episodes stops training early.
        """
        episodes = int(self.cfg["episodes"])
        gamma = float(self.cfg["gamma"])
        batch = int(self.cfg["cuda_batch_size"])
        best, last, last_loss = -float("inf"), 0.0, 0.0
        t0 = time.time()
        for ep in range(episodes):
            if cancel_cb is not None and cancel_cb():
                _log.info("training cancelled at episode %d/%d", ep, episodes)
                break
            obs = self.env.reset()
            done = False
            ep_ret = 0.0
            epsilon = self.eps.value(ep)
            while not done:
                a = select_action(self.model, obs, epsilon, self.device, self.amp)
                next_obs, r, done, _ = self.env.step(a)
                self.buffer.push(torch.from_numpy(obs), a, r, torch.from_numpy(next_obs), done)
                obs = next_obs
                ep_ret += r
                if len(self.buffer) >= batch:
                    last_loss = self._learn_step(batch, gamma)
                    self._maybe_update_target()
                    self._gstep += 1
            best, last = max(best, ep_ret), ep_ret
            if progress_cb is not None:
                vram = float(torch.cuda.max_memory_allocated() / 1024 / 1024)
                progress_cb(ep + 1, episodes, float(last_loss), vram)
            if (ep + 1) % 10 == 0 or ep == episodes - 1:
                _log.info("episode %d/%d return=%.4f eps=%.3f", ep + 1, episodes, ep_ret, epsilon)
        hp = {k: self.cfg[k] for k in ("lr", "gamma", "tau", "cuda_batch_size", "replay_capacity")}
        return TrainResult(episodes=episodes, best_episode_return=float(best),
                           last_episode_return=float(last), train_seconds=time.time() - t0,
                           seed=int(self.cfg["seed"]), hyperparams=hp)
