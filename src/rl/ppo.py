# -*- coding: utf-8 -*-
"""
Single-policy PPO for continuous-global-preference 3-channel blockchain configuration.

Action:
    a = (m_SEC, n_SEC, m_URG, n_URG, m_NOR, n_NOR) in [0,1]^6

State:
- main features: pool statistics + last-round risk observations
- conditional features: global alpha,beta,gamma + continuous aggregation weights
  (w_agg_SEC, w_agg_URG, w_agg_NOR)
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Beta, Categorical


CHANNELS = ("SEC", "URG", "NOR")


@dataclass
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.20
    vf_coef: float = 0.50
    ent_coef: float = 0.01
    lr: float = 3e-4
    update_epochs: int = 4
    batch_size: int = 256
    max_grad_norm: float = 0.5
    device: str = "cpu"
    ref_order_coef: float = 0.08
    ref_anchor_coef: float = 0.015
    cfg_ref_coef: float = 0.06
    cfg_goal_coef: float = 0.16
    selector_joint_coef: float = 3.8
    selector_target_sec_coef: float = 2.30
    selector_target_urg_coef: float = 1.45
    selector_target_nor_coef: float = 1.75
    selector_hard_sample_boost: float = 1.80
    selector_aux_epochs: int = 2
    selector_aux_coef: float = 1.75
    selector_aux_entropy_coef: float = 0.005
    selector_req_align_coef: float = 0.27
    selector_req_align_pressure_mix: float = 0.55
    selector_req_align_target_floor: float = 0.10
    selector_req_align_margin: float = 0.05
    selector_req_align_sec_weight: float = 1.15
    selector_req_align_urg_weight: float = 1.10
    selector_req_align_nor_weight: float = 1.20
    selector_collapse_coef: float = 0.20
    selector_urg_overselect_coef: float = 0.10
    selector_urg_overselect_margin: float = 0.08
    selector_pref_guard_coef: float = 0.30
    selector_target_obey_margin: float = 0.03
    selector_target_obey_sec_coef: float = 1.55
    selector_target_obey_urg_coef: float = 1.20
    selector_target_obey_nor_coef: float = 1.20
    selector_anchor_cfg_coef: float = 0.05
    joint_cfg_detach_backbone: bool = True
    cfg_goal_m_coef: float = 1.0
    cfg_goal_n_under_coef: float = 0.9
    cfg_goal_n_over_coef: float = 2.8
    cfg_goal_n_over_sec_coef: float = 4.2
    cfg_goal_n_over_urg_coef: float = 5.4
    cfg_goal_n_over_nor_coef: float = 1.6
    deployable_action_space: bool = False


class RolloutBuffer:
    def __init__(self) -> None:
        self.states: List[np.ndarray] = []
        self.actions: List[np.ndarray] = []
        self.logps: List[float] = []
        self.rewards: List[float] = []
        self.reward_systems: List[float] = []
        self.reward_proxies: List[float] = []
        self.dones: List[bool] = []
        self.values: List[float] = []
        self.selector_targets: List[int] = []
        self.req_targets: List[int] = []
        self.incoming_counts: List[np.ndarray] = []
        self.selector_soft_targets: List[np.ndarray] = []
        self.cfg_targets: List[np.ndarray] = []

    def add(self, state: np.ndarray, action: np.ndarray, logp: float, reward: float, done: bool, value: float,
            selector_target: Optional[int] = None, selector_soft_target: Optional[np.ndarray] = None,
            cfg_target: Optional[np.ndarray] = None, req_target: Optional[int] = None,
            incoming_counts: Optional[np.ndarray] = None,
            reward_system: Optional[float] = None,
            reward_proxy: Optional[float] = None) -> None:
        self.states.append(np.asarray(state, dtype=np.float32))
        self.actions.append(np.asarray(action, dtype=np.float32))
        self.logps.append(float(logp))
        self.rewards.append(float(reward))
        self.reward_systems.append(float(reward if reward_system is None else reward_system))
        self.reward_proxies.append(float(0.0 if reward_proxy is None else reward_proxy))
        self.dones.append(bool(done))
        self.values.append(float(value))
        self.selector_targets.append(-1 if selector_target is None else int(selector_target))
        self.req_targets.append(-1 if req_target is None else int(req_target))
        if incoming_counts is None:
            self.incoming_counts.append(np.asarray([0.0, 0.0, 0.0], dtype=np.float32))
        else:
            self.incoming_counts.append(np.asarray(incoming_counts, dtype=np.float32))
        if selector_soft_target is None:
            self.selector_soft_targets.append(np.asarray([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float32))
        else:
            self.selector_soft_targets.append(np.asarray(selector_soft_target, dtype=np.float32))
        if cfg_target is None:
            self.cfg_targets.append(np.asarray([-1.0, -1.0], dtype=np.float32))
        else:
            self.cfg_targets.append(np.asarray(cfg_target, dtype=np.float32))

    def clear(self) -> None:
        self.states.clear(); self.actions.clear(); self.logps.clear(); self.rewards.clear(); self.reward_systems.clear(); self.reward_proxies.clear(); self.dones.clear(); self.values.clear(); self.selector_targets.clear(); self.req_targets.clear(); self.incoming_counts.clear(); self.selector_soft_targets.clear(); self.cfg_targets.clear()

    def __len__(self) -> int:
        return len(self.states)


class ActorCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int = 6, cond_dim: int = 6):
        super().__init__()
        self.action_dim = int(action_dim)
        self.mixed_selector_cfg = bool(self.action_dim == 5)
        self.COND_DIM = int(max(0, cond_dim))
        self.MAIN_DIM = int(max(1, state_dim - self.COND_DIM))
        h = 256
        self.main_net = nn.Sequential(
            nn.Linear(self.MAIN_DIM, h), nn.Tanh(),
            nn.Linear(h, h), nn.Tanh(),
        )
        self.cond_net = nn.Sequential(
            nn.Linear(self.COND_DIM, h), nn.Tanh(),
            nn.Linear(h, h), nn.Tanh(),
        ) if self.COND_DIM > 0 else None
        self.film_g = nn.Linear(h, h)
        self.film_b = nn.Linear(h, h)
        self.post = nn.Sequential(nn.Tanh(), nn.Linear(h, h), nn.Tanh())
        if self.mixed_selector_cfg:
            self.selector_head = nn.Linear(h, 3)
            self.channel_emb = nn.Embedding(3, 24)
            self.cfg_head = nn.Sequential(
                nn.Linear(h + 24, h), nn.Tanh(),
                nn.Linear(h, 4),
            )
            self.ref_head = nn.Linear(h, 6)
        else:
            self.ab_head = nn.Linear(h, action_dim * 2)
        self.v_head = nn.Linear(h, 1)
        self.v_head_takeover = nn.Linear(h, 1)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        main = x[..., :self.MAIN_DIM]
        h_main = self.main_net(main)
        if self.COND_DIM > 0 and self.cond_net is not None:
            cond = x[..., self.MAIN_DIM:self.MAIN_DIM + self.COND_DIM]
            h_cond = self.cond_net(cond)
            g = torch.tanh(self.film_g(h_cond))
            b = self.film_b(h_cond)
            z = self.post(h_main * (1.0 + 0.5 * g) + b)
        else:
            z = self.post(h_main)
        return z

    def _value_from_latent(self, z: torch.Tensor, value_mode: str = "base") -> torch.Tensor:
        if str(value_mode).lower() == "takeover":
            return self.v_head_takeover(z).squeeze(-1)
        return self.v_head(z).squeeze(-1)

    def forward(self, x: torch.Tensor, value_mode: str = "base") -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self._encode(x)
        if self.mixed_selector_cfg:
            raise RuntimeError("forward() is only used for continuous Beta mode; use mixed_forward() for action_dim=5.")
        ab = self.ab_head(z)
        v = self._value_from_latent(z, value_mode=value_mode)
        a_raw, b_raw = torch.chunk(ab, 2, dim=-1)
        a = F.softplus(a_raw) + 1.0
        b = F.softplus(b_raw) + 1.0
        return a, b, v

    def mixed_base(self, x: torch.Tensor, value_mode: str = "base") -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self._encode(x)
        selector_logits = self.selector_head(z)
        refs = torch.sigmoid(self.ref_head(z))
        v = self._value_from_latent(z, value_mode=value_mode)
        return z, selector_logits, refs, v

    def mixed_cfg_params(self, z: torch.Tensor, selected_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if selected_idx.dim() == 0:
            selected_idx = selected_idx.unsqueeze(0)
        emb = self.channel_emb(selected_idx.long())
        cfg_in = torch.cat([z, emb], dim=-1)
        ab = self.cfg_head(cfg_in)
        a_raw, b_raw = torch.chunk(ab, 2, dim=-1)
        a = F.softplus(a_raw) + 1.0
        b = F.softplus(b_raw) + 1.0
        return a, b

    @staticmethod
    def dist(a: torch.Tensor, b: torch.Tensor) -> Beta:
        return Beta(a, b)


class PPOAgent:
    def __init__(self, state_dim: int, action_dim: int = 6, cond_dim: int = 6, cfg: Optional[PPOConfig] = None):
        self.cfg = cfg or PPOConfig()
        self.device = torch.device(self.cfg.device)
        self.net = ActorCritic(state_dim=state_dim, action_dim=action_dim, cond_dim=cond_dim).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=float(self.cfg.lr))
        self.anchor_net: Optional[ActorCritic] = None
        self.mixed_selector_cfg = bool(int(action_dim) == 5)
        self.rollout_value_mode: str = "base"

    def set_anchor_from_current(self) -> None:
        self.anchor_net = copy.deepcopy(self.net).to(self.device)
        self.anchor_net.eval()
        for param in self.anchor_net.parameters():
            param.requires_grad_(False)

    def export_model_state(self) -> Dict[str, torch.Tensor]:
        return copy.deepcopy(self.net.state_dict())

    def set_anchor_from_model_state(self, state: Optional[Dict[str, torch.Tensor]]) -> None:
        if not state:
            return
        self.anchor_net = copy.deepcopy(self.net).to(self.device)
        self.anchor_net.load_state_dict(copy.deepcopy(state), strict=True)
        self.anchor_net.eval()
        for param in self.anchor_net.parameters():
            param.requires_grad_(False)

    def set_anchor_from_selector_state(self, state: Optional[Dict[str, Dict[str, torch.Tensor]]]) -> None:
        self.anchor_net = copy.deepcopy(self.net).to(self.device)
        self.anchor_net.eval()
        for param in self.anchor_net.parameters():
            param.requires_grad_(False)
        if (not self.mixed_selector_cfg) or (not state):
            return
        for name in ("main_net", "cond_net", "film_g", "film_b", "post", "selector_head", "ref_head"):
            module = getattr(self.anchor_net, name, None)
            if module is not None and name in state:
                module.load_state_dict(copy.deepcopy(state[name]), strict=True)

    def clear_anchor(self) -> None:
        self.anchor_net = None

    def export_selector_state(self) -> Dict[str, Dict[str, torch.Tensor]]:
        if not self.mixed_selector_cfg:
            return {}
        # Selector behavior depends on the shared encoder z, not only selector_head.
        # Save the encoder with the selector so late cfg-only updates cannot make a
        # restored head operate on a shifted representation.
        state: Dict[str, Dict[str, torch.Tensor]] = {}
        for name in ("main_net", "cond_net", "film_g", "film_b", "post", "selector_head", "ref_head"):
            module = getattr(self.net, name, None)
            if module is not None:
                state[name] = copy.deepcopy(module.state_dict())
        return state

    def load_selector_state(self, state: Optional[Dict[str, Dict[str, torch.Tensor]]]) -> None:
        if (not self.mixed_selector_cfg) or (not state):
            return
        for name in ("main_net", "cond_net", "film_g", "film_b", "post", "selector_head", "ref_head"):
            module = getattr(self.net, name, None)
            if module is not None and name in state:
                module.load_state_dict(copy.deepcopy(state[name]), strict=True)

    def activate_takeover_value(self, reset_from_base: bool = True) -> None:
        if bool(reset_from_base):
            self.net.v_head_takeover.load_state_dict(copy.deepcopy(self.net.v_head.state_dict()))
        self.rollout_value_mode = "takeover"

    def deactivate_takeover_value(self) -> None:
        self.rollout_value_mode = "base"

    @staticmethod
    def _set_requires_grad(module: Optional[nn.Module], enabled: bool) -> None:
        if module is None:
            return
        for param in module.parameters():
            param.requires_grad_(bool(enabled))

    @staticmethod
    def _scale_module_grads(module: Optional[nn.Module], scale: float) -> None:
        if module is None:
            return
        if abs(float(scale) - 1.0) < 1e-8:
            return
        for param in module.parameters():
            if param.grad is not None:
                param.grad.mul_(float(scale))

    def selector_supervised_update(
        self,
        states: np.ndarray,
        hard_targets: np.ndarray,
        soft_targets: np.ndarray,
        epochs: int = 1,
        batch_size: int = 256,
        lr_scale: float = 1.0,
        entropy_coef: float = 0.002,
        update_backbone: bool = False,
    ) -> Dict[str, float]:
        if (not self.mixed_selector_cfg) or states is None or len(states) == 0:
            return {"selector_refresh_loss": 0.0, "selector_refresh_acc": 0.0, "selector_refresh_steps": 0.0}
        states_t = torch.tensor(np.asarray(states, dtype=np.float32), dtype=torch.float32, device=self.device)
        hard_t = torch.tensor(np.asarray(hard_targets, dtype=np.int64), dtype=torch.long, device=self.device)
        soft_t = torch.tensor(np.asarray(soft_targets, dtype=np.float32), dtype=torch.float32, device=self.device)
        valid = hard_t >= 0
        if not bool(valid.any().item()):
            return {"selector_refresh_loss": 0.0, "selector_refresh_acc": 0.0, "selector_refresh_steps": 0.0}
        states_t = states_t[valid]
        hard_t = hard_t[valid]
        soft_t = soft_t[valid]
        n = int(states_t.shape[0])
        bs = int(max(1, min(int(batch_size), n)))
        prev_lrs = [float(group["lr"]) for group in self.opt.param_groups]
        scaled_lr = float(self.cfg.lr) * float(max(0.0, lr_scale))
        for group in self.opt.param_groups:
            group["lr"] = scaled_lr
        loss_sum = 0.0
        acc_sum = 0.0
        steps = 0
        frozen_modules: List[Optional[nn.Module]] = []
        if not bool(update_backbone):
            frozen_modules = [self.net.main_net, self.net.cond_net, self.net.film_g, self.net.film_b, self.net.post]
        try:
            for module in frozen_modules:
                self._set_requires_grad(module, False)
            for _ in range(int(max(1, epochs))):
                idx = torch.randperm(n, device=self.device)
                for start in range(0, n, bs):
                    b = idx[start:start + bs]
                    _, selector_logits, _, _ = self.net.mixed_base(states_t[b], value_mode="base")
                    loss_sel = self._selector_supervised_loss(selector_logits, hard_t[b], soft_t[b])
                    entropy = Categorical(logits=selector_logits).entropy().mean()
                    loss = loss_sel - float(max(0.0, entropy_coef)) * entropy
                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        list(self.net.selector_head.parameters()) + list(self.net.ref_head.parameters()),
                        float(self.cfg.max_grad_norm),
                    )
                    self.opt.step()
                    with torch.no_grad():
                        pred = torch.argmax(selector_logits, dim=-1)
                        acc = (pred == hard_t[b]).float().mean()
                    loss_sum += float(loss_sel.item())
                    acc_sum += float(acc.item())
                    steps += 1
        finally:
            for module in frozen_modules:
                self._set_requires_grad(module, True)
            for group, prev_lr in zip(self.opt.param_groups, prev_lrs):
                group["lr"] = prev_lr
        steps = max(1, steps)
        return {
            "selector_refresh_loss": loss_sum / steps,
            "selector_refresh_acc": acc_sum / steps,
            "selector_refresh_steps": float(steps),
        }

    @torch.no_grad()
    def _selector_metadata(
        self,
        selector_logits: torch.Tensor,
        selected_idx: torch.Tensor,
        *,
        decision_mode: str,
        forced_selector_idx: Optional[int] = None,
    ) -> Dict[str, Any]:
        probs_t = F.softmax(selector_logits, dim=-1)
        entropy_t = Categorical(logits=selector_logits).entropy()
        logits = selector_logits.squeeze(0).detach().cpu().numpy().astype(np.float32)
        probs = probs_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
        selected_idx_i = int(selected_idx.reshape(-1)[0].item())
        selected_idx_i = int(np.clip(selected_idx_i, 0, len(CHANNELS) - 1))
        return {
            "selector_logits": [float(x) for x in logits.tolist()],
            "selector_probs": [float(x) for x in probs.tolist()],
            "selector_entropy": float(entropy_t.reshape(-1)[0].item()),
            "policy_selected_idx": int(selected_idx_i),
            "policy_selected_ch": str(CHANNELS[selected_idx_i]),
            "selector_decision_mode": str(decision_mode),
            "forced_selector_idx": None if forced_selector_idx is None else int(forced_selector_idx),
        }

    @torch.no_grad()
    def act_with_metadata(self, state: np.ndarray, policy_scope: str = "full") -> Tuple[np.ndarray, float, float, Dict[str, Any]]:
        s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        if self.mixed_selector_cfg:
            z, selector_logits, _, v = self.net.mixed_base(s, value_mode=self.rollout_value_mode)
            sel_dist = Categorical(logits=selector_logits)
            sel_idx = sel_dist.sample()
            a, b = self.net.mixed_cfg_params(z, sel_idx)
            cfg_dist = self.net.dist(a, b)
            cfg_action = cfg_dist.sample()
            action = torch.zeros((1, 5), dtype=torch.float32, device=self.device)
            action[0, int(sel_idx.item())] = 1.0
            action[0, 3:] = cfg_action
            sel_logp = sel_dist.log_prob(sel_idx)
            cfg_logp = cfg_dist.log_prob(cfg_action).sum(dim=-1)
            scope = str(policy_scope).lower()
            if scope in {"cfg", "config", "config_only", "cfg_only", "cfg_selector_bc", "cfg_sel_bc"}:
                logp = cfg_logp
            elif scope in {"selector", "selector_only", "sel"}:
                logp = sel_logp
            else:
                logp = sel_logp + cfg_logp
            meta = self._selector_metadata(
                selector_logits,
                sel_idx,
                decision_mode="sample",
            )
            meta["policy_scope"] = str(policy_scope)
            return action.squeeze(0).cpu().numpy(), float(logp.item()), float(v.item()), meta
        a, b, v = self.net(s)
        dist = self.net.dist(a, b)
        action = dist.sample()
        logp = dist.log_prob(action).sum(dim=-1)
        return action.squeeze(0).cpu().numpy(), float(logp.item()), float(v.item()), {
            "selector_decision_mode": "continuous",
            "policy_scope": str(policy_scope),
        }

    @torch.no_grad()
    def act(self, state: np.ndarray, policy_scope: str = "full") -> Tuple[np.ndarray, float, float]:
        action, logp, value, _ = self.act_with_metadata(state, policy_scope=policy_scope)
        return action, logp, value

    @torch.no_grad()
    def act_with_selector_metadata(
        self,
        state: np.ndarray,
        selector_idx: int,
        include_selector_logp: bool = True,
    ) -> Tuple[np.ndarray, float, float, Dict[str, Any]]:
        s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        if not self.mixed_selector_cfg:
            action, logp, value, meta = self.act_with_metadata(state)
            meta["forced_selector_idx"] = int(selector_idx)
            return action, logp, value, meta
        z, selector_logits, _, v = self.net.mixed_base(s, value_mode=self.rollout_value_mode)
        sel_idx = torch.tensor([int(selector_idx)], dtype=torch.long, device=self.device)
        sel_dist = Categorical(logits=selector_logits)
        a, b = self.net.mixed_cfg_params(z, sel_idx)
        cfg_dist = self.net.dist(a, b)
        cfg_action = cfg_dist.sample()
        action = torch.zeros((1, 5), dtype=torch.float32, device=self.device)
        action[0, int(sel_idx.item())] = 1.0
        action[0, 3:] = cfg_action
        cfg_logp = cfg_dist.log_prob(cfg_action).sum(dim=-1)
        logp = cfg_logp
        if bool(include_selector_logp):
            logp = sel_dist.log_prob(sel_idx) + cfg_logp
        meta = self._selector_metadata(
            selector_logits,
            sel_idx,
            decision_mode="forced",
            forced_selector_idx=int(selector_idx),
        )
        return action.squeeze(0).cpu().numpy(), float(logp.item()), float(v.item()), meta

    @torch.no_grad()
    def act_with_selector(self, state: np.ndarray, selector_idx: int, include_selector_logp: bool = True) -> Tuple[np.ndarray, float, float]:
        action, logp, value, _ = self.act_with_selector_metadata(
            state,
            selector_idx=int(selector_idx),
            include_selector_logp=bool(include_selector_logp),
        )
        return action, logp, value

    @torch.no_grad()
    def act_deterministic_with_metadata(self, state: np.ndarray) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        if self.mixed_selector_cfg:
            z, selector_logits, _, v = self.net.mixed_base(s, value_mode=self.rollout_value_mode)
            sel_idx = torch.argmax(selector_logits, dim=-1)
            a, b = self.net.mixed_cfg_params(z, sel_idx)
            cfg_mean = a / (a + b)
            action = torch.zeros((1, 5), dtype=torch.float32, device=self.device)
            action[0, int(sel_idx.item())] = 1.0
            action[0, 3:] = cfg_mean
            meta = self._selector_metadata(
                selector_logits,
                sel_idx,
                decision_mode="deterministic",
            )
            return action.squeeze(0).cpu().numpy(), float(v.item()), meta
        a, b, v = self.net(s, value_mode=self.rollout_value_mode)
        action = a / (a + b)
        return action.squeeze(0).cpu().numpy(), float(v.item()), {
            "selector_decision_mode": "continuous_deterministic",
        }

    @torch.no_grad()
    def act_deterministic(self, state: np.ndarray) -> Tuple[np.ndarray, float]:
        action, value, _ = self.act_deterministic_with_metadata(state)
        return action, value

    def evaluate(self, states: torch.Tensor, actions: torch.Tensor, value_mode: str = "base", policy_scope: str = "full", detach_cfg_backbone: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        if self.mixed_selector_cfg:
            z = self.net._encode(states)
            selector_logits = self.net.selector_head(z)
            refs = torch.sigmoid(self.net.ref_head(z))
            selected_idx = torch.argmax(actions[:, :3], dim=-1)
            z_cfg = z.detach() if bool(detach_cfg_backbone) else z
            a, b = self.net.mixed_cfg_params(z_cfg, selected_idx)
            v = self.net._value_from_latent(z_cfg if bool(detach_cfg_backbone) else z, value_mode=value_mode)
            sel_dist = Categorical(logits=selector_logits)
            cfg_dist = self.net.dist(a, b)
            cfg_actions = torch.clamp(actions[:, 3:5], 1e-4, 1.0 - 1e-4)
            sel_logp = sel_dist.log_prob(selected_idx)
            cfg_logp = cfg_dist.log_prob(cfg_actions).sum(dim=-1)
            sel_ent = sel_dist.entropy()
            cfg_ent = cfg_dist.entropy().sum(dim=-1)
            scope = str(policy_scope).lower()
            if scope in {"cfg", "config", "config_only", "cfg_only", "cfg_selector_bc", "cfg_sel_bc"}:
                logp = cfg_logp
                ent = cfg_ent
            elif scope in {"selector", "selector_only", "sel"}:
                logp = sel_logp
                ent = sel_ent
            else:
                logp = sel_logp + cfg_logp
                ent = sel_ent + cfg_ent
            extras = {
                "selector_logits": selector_logits,
                "refs": refs,
                "cfg_mean": a / (a + b),
                "selected_idx": selected_idx,
                "selector_logp": sel_logp,
                "cfg_logp": cfg_logp,
                "selector_entropy": sel_ent,
                "cfg_entropy": cfg_ent,
            }
            return logp, ent, v, extras
        a, b, v = self.net(states, value_mode=value_mode)
        dist = self.net.dist(a, b)
        logp = dist.log_prob(actions).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        return logp, ent, v, {}

    def _selector_supervised_loss(
        self,
        selector_logits: torch.Tensor,
        hard_targets: torch.Tensor,
        soft_targets: torch.Tensor,
    ) -> torch.Tensor:
        log_probs = F.log_softmax(selector_logits, dim=-1)
        soft_targets = torch.clamp(soft_targets, 1e-6, 1.0)
        soft_targets = soft_targets / soft_targets.sum(dim=-1, keepdim=True)
        soft_sorted, _ = torch.sort(soft_targets, dim=-1, descending=True)
        oracle_margin = soft_sorted[:, 0] - soft_sorted[:, 1]
        sample_weight = (0.70 + 0.60 * oracle_margin).detach()
        target_weight = torch.ones_like(sample_weight)
        target_weight = torch.where(
            hard_targets == 0,
            torch.full_like(target_weight, float(self.cfg.selector_target_sec_coef)),
            target_weight,
        )
        target_weight = torch.where(
            hard_targets == 1,
            torch.full_like(target_weight, float(self.cfg.selector_target_urg_coef)),
            target_weight,
        )
        target_weight = torch.where(
            hard_targets == 2,
            torch.full_like(target_weight, float(self.cfg.selector_target_nor_coef)),
            target_weight,
        )
        sample_weight = sample_weight * target_weight.detach()
        pred_targets = torch.argmax(selector_logits, dim=-1)
        hard_mask = (pred_targets != hard_targets).float()
        sample_weight = sample_weight * (
            1.0 + hard_mask * max(0.0, float(self.cfg.selector_hard_sample_boost) - 1.0)
        )
        loss_sel_soft = -(soft_targets * log_probs).sum(dim=-1)
        loss_sel_soft = (loss_sel_soft * sample_weight).mean()
        hard_ce = F.cross_entropy(selector_logits, hard_targets, reduction="none")
        loss_sel_hard = (hard_ce * sample_weight).mean()
        return 0.75 * loss_sel_soft + 0.25 * loss_sel_hard

    def update(
        self,
        buf: RolloutBuffer,
        selector_bc_coef: float = 0.0,
        update_mode: str = "joint",
        selector_joint_scale: float = 1.0,
        selector_aux_scale: float = 1.0,
        selector_req_align_scale: float = 1.0,
        selector_pref_guard_scale: float = 1.0,
        selector_urg_overselect_scale: float = 1.0,
        selector_collapse_scale: float = 1.0,
        selector_anchor_kl_coef: float = 0.0,
        selector_anchor_cfg_scale: float = 1.0,
        ent_coef_scale: float = 1.0,
        lr_scale: float = 1.0,
        reward_system_scale: float = 1.0,
        reward_proxy_scale: float = 1.0,
        update_epochs_override: Optional[int] = None,
        value_mode: str = "base",
        freeze_selector: bool = False,
        freeze_backbone: bool = False,
        selector_grad_scale: float = 1.0,
        policy_scope: str = "full",
    ) -> Dict[str, float]:
        if len(buf) < 8:
            return {
                "loss": 0.0, "loss_pi": 0.0, "loss_vf": 0.0, "entropy": 0.0,
                "loss_sel": 0.0, "loss_sel_aux": 0.0, "loss_req_align": 0.0, "loss_sel_pref_guard": 0.0, "loss_sel_urg_overselect": 0.0, "loss_sel_collapse": 0.0,
                "loss_sel_anchor_kl": 0.0,
                "loss_cfg_anchor": 0.0,
                "loss_ref_order": 0.0, "loss_ref_anchor": 0.0, "loss_cfg_ref": 0.0, "loss_cfg_goal": 0.0,
                "update_mode": str(update_mode),
                "policy_scope": str(policy_scope),
            }
        update_mode_l = str(update_mode).lower()
        selector_pretrain_mode = bool(self.mixed_selector_cfg and update_mode_l == "selector_pretrain")
        config_pretrain_mode = bool(self.mixed_selector_cfg and update_mode_l == "config_pretrain")
        selector_block_mode = bool(self.mixed_selector_cfg and update_mode_l == "selector_block")
        config_block_mode = bool(self.mixed_selector_cfg and update_mode_l == "config_block")
        config_late_mode = bool(self.mixed_selector_cfg and update_mode_l in {"joint_config_late", "config_late_stable"})
        policy_scope_l = str(policy_scope).lower()
        if config_pretrain_mode:
            policy_scope_l = "cfg"
        elif selector_block_mode:
            policy_scope_l = "selector"
        elif config_block_mode:
            policy_scope_l = "cfg"
        if policy_scope_l in {"cfg", "config", "config_only", "cfg_only"}:
            policy_scope_l = "cfg"
        elif policy_scope_l in {"cfg_selector_bc", "cfg_sel_bc"}:
            policy_scope_l = "cfg_selector_bc"
        elif policy_scope_l in {"selector", "selector_only", "sel"}:
            policy_scope_l = "selector"
        else:
            policy_scope_l = "full"
        pure_cfg_update = bool(self.mixed_selector_cfg and policy_scope_l == "cfg")
        detach_cfg_backbone = bool(
            pure_cfg_update
            or (
                self.mixed_selector_cfg
                and bool(getattr(self.cfg, "joint_cfg_detach_backbone", False))
                and (update_mode_l in {"joint", "config_block"} or config_late_mode)
                and policy_scope_l in {"full", "cfg", "cfg_selector_bc"}
            )
        )
        states = torch.tensor(np.stack(buf.states), dtype=torch.float32, device=self.device)
        actions = torch.tensor(np.stack(buf.actions), dtype=torch.float32, device=self.device)
        old_logps = torch.tensor(np.asarray(buf.logps, dtype=np.float32), device=self.device)
        total_rewards = np.asarray(buf.rewards, dtype=np.float32)
        reward_systems = np.asarray(buf.reward_systems, dtype=np.float32)
        reward_proxies = np.asarray(buf.reward_proxies, dtype=np.float32)
        rewards = (
            float(reward_system_scale) * reward_systems
            + float(reward_proxy_scale) * reward_proxies
        ).astype(np.float32)
        if (
            abs(float(reward_system_scale) - 1.0) < 1e-8
            and abs(float(reward_proxy_scale) - 1.0) < 1e-8
            and len(buf.reward_systems) == 0
        ):
            rewards = total_rewards
        dones = np.asarray(buf.dones, dtype=np.bool_)
        values = np.asarray(buf.values, dtype=np.float32)
        selector_targets = torch.tensor(np.asarray(buf.selector_targets, dtype=np.int64), dtype=torch.long, device=self.device)
        req_targets = torch.tensor(np.asarray(buf.req_targets, dtype=np.int64), dtype=torch.long, device=self.device)
        incoming_counts = torch.tensor(np.stack(buf.incoming_counts), dtype=torch.float32, device=self.device)
        selector_soft_targets = torch.tensor(np.stack(buf.selector_soft_targets), dtype=torch.float32, device=self.device)
        cfg_targets = torch.tensor(np.stack(buf.cfg_targets), dtype=torch.float32, device=self.device)

        adv = np.zeros_like(rewards, dtype=np.float32)
        lastgaelam = 0.0
        last_value = 0.0
        for t in reversed(range(len(rewards))):
            nonterminal = 0.0 if dones[t] else 1.0
            next_value = last_value if t == len(rewards) - 1 else values[t + 1]
            delta = rewards[t] + float(self.cfg.gamma) * next_value * nonterminal - values[t]
            lastgaelam = delta + float(self.cfg.gamma) * float(self.cfg.gae_lambda) * nonterminal * lastgaelam
            adv[t] = lastgaelam
            last_value = values[t]

        returns = adv + values
        adv_t = torch.tensor(adv, dtype=torch.float32, device=self.device)
        ret_t = torch.tensor(returns, dtype=torch.float32, device=self.device)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        n = len(buf)
        bs = int(min(self.cfg.batch_size, n))
        loss_pi_sum = 0.0; loss_vf_sum = 0.0; ent_sum = 0.0; loss_sum = 0.0; steps = 0
        loss_sel_sum = 0.0; loss_ref_order_sum = 0.0; loss_ref_anchor_sum = 0.0; loss_cfg_ref_sum = 0.0; loss_cfg_goal_sum = 0.0
        loss_req_align_sum = 0.0; loss_sel_pref_guard_sum = 0.0; loss_sel_collapse_sum = 0.0; loss_sel_urg_overselect_sum = 0.0
        loss_sel_anchor_kl_sum = 0.0
        loss_cfg_anchor_sum = 0.0
        loss_sel_aux_sum = 0.0; aux_steps = 0
        ref_anchor = torch.tensor([0.82, 0.14, 0.46, 0.80, 0.12, 0.52], dtype=torch.float32, device=self.device).unsqueeze(0)
        update_epochs = int(max(1, round(float(self.cfg.update_epochs if update_epochs_override is None else update_epochs_override))))
        prev_lrs = [float(group["lr"]) for group in self.opt.param_groups]
        scaled_lr = float(self.cfg.lr) * float(max(0.0, lr_scale))
        for group in self.opt.param_groups:
            group["lr"] = scaled_lr
        ent_coef = float(self.cfg.ent_coef) * float(max(0.0, ent_coef_scale))
        frozen_modules: List[Tuple[Optional[nn.Module], bool]] = []
        if bool(freeze_backbone) or bool(config_pretrain_mode) or bool(pure_cfg_update):
            for module in (self.net.main_net, self.net.cond_net, self.net.film_g, self.net.film_b, self.net.post):
                if module is not None:
                    frozen_modules.append((module, True))
        if (bool(freeze_selector) or bool(pure_cfg_update)) and self.mixed_selector_cfg:
            for module in (self.net.selector_head, self.net.ref_head):
                frozen_modules.append((module, True))
        if bool(config_pretrain_mode) and self.mixed_selector_cfg:
            frozen_modules.append((self.net.selector_head, True))
        if str(value_mode).lower() == "takeover":
            frozen_modules.append((self.net.v_head, True))
        for module, _ in frozen_modules:
            self._set_requires_grad(module, False)
        for _ in range(update_epochs):
            idx = torch.randperm(n, device=self.device)
            for start in range(0, n, bs):
                batch_idx = idx[start:start + bs]
                b_states = states[batch_idx]
                b_actions = actions[batch_idx]
                b_old_logp = old_logps[batch_idx]
                b_adv = adv_t[batch_idx]
                b_ret = ret_t[batch_idx]
                b_sel_targets = selector_targets[batch_idx]
                b_req_targets = req_targets[batch_idx]
                b_incoming_counts = incoming_counts[batch_idx]
                b_sel_soft_targets = selector_soft_targets[batch_idx]
                b_cfg_targets = cfg_targets[batch_idx]
                logp, ent, v, extras = self.evaluate(
                    b_states,
                    b_actions,
                    value_mode=value_mode,
                    policy_scope=policy_scope_l,
                    detach_cfg_backbone=detach_cfg_backbone,
                )
                if selector_pretrain_mode:
                    loss_pi = torch.tensor(0.0, dtype=torch.float32, device=self.device)
                    loss_vf = torch.tensor(0.0, dtype=torch.float32, device=self.device)
                    entropy = torch.tensor(0.0, dtype=torch.float32, device=self.device)
                else:
                    ratio = torch.exp(logp - b_old_logp)
                    surr1 = ratio * b_adv
                    surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * b_adv
                    loss_pi = -torch.min(surr1, surr2).mean()
                    loss_vf = F.mse_loss(v, b_ret)
                    entropy = ent.mean()
                loss_sel = torch.tensor(0.0, dtype=torch.float32, device=self.device)
                loss_ref_order = torch.tensor(0.0, dtype=torch.float32, device=self.device)
                loss_ref_anchor = torch.tensor(0.0, dtype=torch.float32, device=self.device)
                loss_cfg_ref = torch.tensor(0.0, dtype=torch.float32, device=self.device)
                loss_cfg_goal = torch.tensor(0.0, dtype=torch.float32, device=self.device)
                loss_req_align = torch.tensor(0.0, dtype=torch.float32, device=self.device)
                loss_sel_pref_guard = torch.tensor(0.0, dtype=torch.float32, device=self.device)
                loss_sel_collapse = torch.tensor(0.0, dtype=torch.float32, device=self.device)
                loss_sel_anchor_kl = torch.tensor(0.0, dtype=torch.float32, device=self.device)
                loss_cfg_anchor = torch.tensor(0.0, dtype=torch.float32, device=self.device)
                selector_entropy = torch.tensor(0.0, dtype=torch.float32, device=self.device)
                if self.mixed_selector_cfg:
                    selector_logits = extras["selector_logits"]
                    refs = extras["refs"]
                    cfg_mean = extras["cfg_mean"]
                    selected_idx = extras["selected_idx"]
                    selector_probs = F.softmax(selector_logits, dim=-1)
                    selector_entropy = Categorical(logits=selector_logits).entropy().mean()
                    selector_trainable = (not bool(freeze_selector)) and policy_scope_l != "cfg"
                    config_loss_trainable = not bool(selector_block_mode)
                    ref_aux_trainable = bool(config_loss_trainable and not pure_cfg_update)
                    if selector_trainable and (not config_pretrain_mode) and float(selector_bc_coef) > 0.0:
                        valid_mask = b_sel_targets >= 0
                        if bool(valid_mask.any().item()):
                            loss_sel = self._selector_supervised_loss(
                                selector_logits=selector_logits[valid_mask],
                                hard_targets=b_sel_targets[valid_mask],
                                soft_targets=b_sel_soft_targets[valid_mask],
                            )
                    m_refs = refs[:, :3]
                    n_refs = refs[:, 3:]
                    m_sec, m_urg, m_nor = m_refs[:, 0], m_refs[:, 1], m_refs[:, 2]
                    n_sec, n_urg, n_nor = n_refs[:, 0], n_refs[:, 1], n_refs[:, 2]
                    if ref_aux_trainable:
                        margin_m = 0.06
                        margin_n = 0.08
                        loss_ref_order = (
                            F.relu(m_nor - m_sec + margin_m).mean()
                            + F.relu(m_urg - m_nor + margin_m).mean()
                            + F.relu(n_nor - n_sec + margin_n).mean()
                            + F.relu(n_urg - n_nor + margin_n).mean()
                        )
                        loss_ref_anchor = F.mse_loss(refs, ref_anchor.expand_as(refs))
                        selected_m_ref = torch.gather(m_refs, 1, selected_idx.unsqueeze(1)).squeeze(1)
                        selected_n_ref = torch.gather(n_refs, 1, selected_idx.unsqueeze(1)).squeeze(1)
                        if bool(getattr(self.cfg, "deployable_action_space", False)):
                            selected_n_ref = torch.where(
                                b_cfg_targets[:, 1] >= 0.0,
                                b_cfg_targets[:, 1],
                                selected_n_ref,
                            )
                        else:
                            selected_n_ref = torch.where(
                                (selected_idx == 0) | (selected_idx == 1) | (selected_idx == 2),
                                torch.full_like(selected_n_ref, 0.5),
                                selected_n_ref,
                            )
                        selected_ref = torch.stack([selected_m_ref, selected_n_ref], dim=-1)
                        if bool(detach_cfg_backbone):
                            selected_ref = selected_ref.detach()
                        loss_cfg_ref = F.smooth_l1_loss(cfg_mean, selected_ref)
                    if config_loss_trainable:
                        cfg_valid_mask = torch.all(b_cfg_targets >= 0.0, dim=-1)
                        if bool(cfg_valid_mask.any().item()):
                            cfg_delta = cfg_mean[cfg_valid_mask] - b_cfg_targets[cfg_valid_mask]
                            selected_idx_valid = selected_idx[cfg_valid_mask]
                            m_delta = cfg_delta[:, 0]
                            n_delta = cfg_delta[:, 1]
                            loss_m = F.smooth_l1_loss(m_delta, torch.zeros_like(m_delta), reduction="mean")
                            n_over_raw = F.smooth_l1_loss(torch.relu(n_delta), torch.zeros_like(n_delta), reduction="none")
                            n_under = F.smooth_l1_loss(torch.relu(-n_delta), torch.zeros_like(n_delta), reduction="mean")
                            over_weight = torch.ones_like(n_over_raw)
                            over_weight = torch.where(
                                selected_idx_valid == 0,
                                torch.full_like(over_weight, float(self.cfg.cfg_goal_n_over_sec_coef)),
                                over_weight,
                            )
                            over_weight = torch.where(
                                selected_idx_valid == 1,
                                torch.full_like(over_weight, float(self.cfg.cfg_goal_n_over_urg_coef)),
                                over_weight,
                            )
                            over_weight = torch.where(
                                selected_idx_valid == 2,
                                torch.full_like(over_weight, float(self.cfg.cfg_goal_n_over_nor_coef)),
                                over_weight,
                            )
                            n_over = (n_over_raw * over_weight).mean()
                            loss_cfg_goal = (
                                float(self.cfg.cfg_goal_m_coef) * loss_m
                                + float(self.cfg.cfg_goal_n_under_coef) * n_under
                                + float(self.cfg.cfg_goal_n_over_coef) * n_over
                            )
                    loss_sel_urg_overselect = torch.tensor(0.0, dtype=torch.float32, device=self.device)
                    req_hist = None
                    sel_hist = selector_probs.mean(dim=0)
                    desired_hist = torch.clamp(b_sel_soft_targets.mean(dim=0), min=1e-6)
                    desired_hist = desired_hist / torch.clamp(torch.sum(desired_hist), min=1e-6)
                    incoming_total = torch.sum(b_incoming_counts)
                    if bool((incoming_total > 0.0).item()):
                        req_hist = torch.sum(b_incoming_counts, dim=0)
                        req_hist = req_hist / torch.clamp(torch.sum(req_hist), min=1e-6)
                    else:
                        req_valid_mask = b_req_targets >= 0
                        if bool(req_valid_mask.any().item()):
                            req_hist = F.one_hot(b_req_targets[req_valid_mask], num_classes=3).float().mean(dim=0)
                            sel_hist = selector_probs[req_valid_mask].mean(dim=0)
                    if req_hist is not None:
                        pressure_mix = float(np.clip(self.cfg.selector_req_align_pressure_mix, 0.0, 1.0))
                        desired_hist = (
                            (1.0 - pressure_mix) * req_hist
                            + pressure_mix * desired_hist
                        )
                        desired_hist = desired_hist / torch.clamp(torch.sum(desired_hist), min=1e-6)
                    align_floor = float(np.clip(self.cfg.selector_req_align_target_floor, 0.0, 0.40))
                    align_gate = torch.relu(desired_hist - align_floor) / float(max(1e-6, 1.0 - align_floor))
                    under_margin = float(max(0.02, self.cfg.selector_req_align_margin))
                    sec_shortfall = torch.relu(desired_hist[0] - sel_hist[0] - under_margin)
                    urg_shortfall = torch.relu(desired_hist[1] - sel_hist[1] - under_margin)
                    nor_shortfall = torch.relu(desired_hist[2] - sel_hist[2] - under_margin)
                    sec_weight = float(max(0.0, self.cfg.selector_req_align_sec_weight))
                    urg_weight = float(max(0.0, self.cfg.selector_req_align_urg_weight))
                    nor_weight = float(max(0.0, self.cfg.selector_req_align_nor_weight))
                    align_weight = (
                        sec_weight * align_gate[0]
                        + urg_weight * align_gate[1]
                        + nor_weight * align_gate[2]
                    )
                    if selector_trainable and (not config_pretrain_mode) and bool((align_weight > 0.0).item()):
                        loss_req_align = (
                            sec_weight * align_gate[0] * sec_shortfall
                            + urg_weight * align_gate[1] * urg_shortfall
                            + nor_weight * align_gate[2] * nor_shortfall
                        ) / torch.clamp(align_weight, min=1e-6)
                    urg_margin = float(max(0.0, self.cfg.selector_urg_overselect_margin))
                    # Use the mixed desired share instead of raw incoming counts so a
                    # low-volume channel is only protected when its demand/pressure is
                    # actually meaningful in the current batch.
                    if selector_trainable and not config_pretrain_mode:
                        loss_sel_urg_overselect = torch.relu(sel_hist[1] - desired_hist[1] - urg_margin)
                        loss_sel_collapse = torch.relu(torch.max(sel_hist) - 0.58)
                    soft_sorted, _ = torch.sort(b_sel_soft_targets, dim=-1, descending=True)
                    pref_gap = soft_sorted[:, 0] - soft_sorted[:, 1]
                    pref_guard_weight = torch.relu(pref_gap - 0.08) / 0.92
                    if selector_trainable and (not config_pretrain_mode) and bool((pref_guard_weight > 0.0).any().item()):
                        target_peak = soft_sorted[:, 0]
                        selected_target_prob = torch.sum(selector_probs * b_sel_soft_targets, dim=-1)
                        obey_gap = torch.relu(
                            target_peak - selected_target_prob - float(max(0.0, self.cfg.selector_target_obey_margin))
                        )
                        obey_scale = torch.ones_like(obey_gap)
                        obey_scale = torch.where(
                            b_sel_targets == 0,
                            torch.full_like(obey_scale, float(self.cfg.selector_target_obey_sec_coef)),
                            obey_scale,
                        )
                        obey_scale = torch.where(
                            b_sel_targets == 1,
                            torch.full_like(obey_scale, float(self.cfg.selector_target_obey_urg_coef)),
                            obey_scale,
                        )
                        obey_scale = torch.where(
                            b_sel_targets == 2,
                            torch.full_like(obey_scale, float(self.cfg.selector_target_obey_nor_coef)),
                            obey_scale,
                        )
                        per_sample_guard = F.kl_div(
                            F.log_softmax(selector_logits, dim=-1),
                            b_sel_soft_targets,
                            reduction="none",
                        ).sum(dim=-1)
                        per_sample_guard = per_sample_guard + obey_scale * obey_gap
                        loss_sel_pref_guard = (per_sample_guard * pref_guard_weight).sum() / torch.clamp(pref_guard_weight.sum(), min=1e-6)
                    if selector_trainable and (not config_pretrain_mode) and self.anchor_net is not None and float(selector_anchor_kl_coef) > 0.0:
                        with torch.no_grad():
                            anchor_z, anchor_selector_logits, _, _ = self.anchor_net.mixed_base(
                                b_states,
                                value_mode=value_mode,
                            )
                        anchor_probs = F.softmax(anchor_selector_logits, dim=-1)
                        loss_sel_anchor_kl = F.kl_div(
                            F.log_softmax(selector_logits, dim=-1),
                            anchor_probs,
                            reduction="batchmean",
                        )
                    if config_loss_trainable and self.anchor_net is not None and float(selector_anchor_cfg_scale) > 0.0:
                        with torch.no_grad():
                            anchor_z, _, _, _ = self.anchor_net.mixed_base(
                                b_states,
                                value_mode=value_mode,
                            )
                            anchor_a, anchor_b = self.anchor_net.mixed_cfg_params(anchor_z, selected_idx)
                            anchor_cfg_mean = anchor_a / (anchor_a + anchor_b)
                        loss_cfg_anchor = F.smooth_l1_loss(cfg_mean, anchor_cfg_mean)
                if selector_pretrain_mode:
                    loss = (
                        float(selector_bc_coef) * loss_sel
                        + float(self.cfg.ref_order_coef) * loss_ref_order
                        + float(self.cfg.ref_anchor_coef) * loss_ref_anchor
                        + float(self.cfg.cfg_ref_coef) * loss_cfg_ref
                        + float(self.cfg.cfg_goal_coef) * loss_cfg_goal
                        - 0.01 * selector_entropy
                    )
                    entropy = selector_entropy
                else:
                    loss = (
                        loss_pi
                        + self.cfg.vf_coef * loss_vf
                        - ent_coef * entropy
                        + float(selector_bc_coef) * float(self.cfg.selector_joint_coef) * float(selector_joint_scale) * loss_sel
                        + float(self.cfg.ref_order_coef) * loss_ref_order
                        + float(self.cfg.ref_anchor_coef) * loss_ref_anchor
                        + float(self.cfg.cfg_ref_coef) * loss_cfg_ref
                        + float(self.cfg.cfg_goal_coef) * loss_cfg_goal
                        + float(self.cfg.selector_req_align_coef) * float(selector_req_align_scale) * loss_req_align
                        + float(self.cfg.selector_pref_guard_coef) * float(selector_pref_guard_scale) * loss_sel_pref_guard
                        + float(self.cfg.selector_urg_overselect_coef) * float(selector_urg_overselect_scale) * loss_sel_urg_overselect
                        + float(self.cfg.selector_collapse_coef) * float(selector_collapse_scale) * loss_sel_collapse
                        + float(max(0.0, selector_anchor_kl_coef)) * loss_sel_anchor_kl
                        + float(self.cfg.selector_anchor_cfg_coef) * float(max(0.0, selector_anchor_cfg_scale)) * loss_cfg_anchor
                )
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                if self.mixed_selector_cfg:
                    self._scale_module_grads(self.net.selector_head, float(selector_grad_scale))
                    self._scale_module_grads(self.net.ref_head, float(selector_grad_scale))
                nn.utils.clip_grad_norm_(self.net.parameters(), float(self.cfg.max_grad_norm))
                self.opt.step()
                loss_pi_sum += float(loss_pi.item()); loss_vf_sum += float(loss_vf.item()); ent_sum += float(entropy.item()); loss_sum += float(loss.item()); steps += 1
                loss_sel_sum += float(loss_sel.item()); loss_ref_order_sum += float(loss_ref_order.item()); loss_ref_anchor_sum += float(loss_ref_anchor.item()); loss_cfg_ref_sum += float(loss_cfg_ref.item()); loss_cfg_goal_sum += float(loss_cfg_goal.item())
                loss_req_align_sum += float(loss_req_align.item()); loss_sel_pref_guard_sum += float(loss_sel_pref_guard.item()); loss_sel_collapse_sum += float(loss_sel_collapse.item()); loss_sel_urg_overselect_sum += float(loss_sel_urg_overselect.item())
                loss_sel_anchor_kl_sum += float(loss_sel_anchor_kl.item())
                loss_cfg_anchor_sum += float(loss_cfg_anchor.item())
        if (
            self.mixed_selector_cfg
            and (not selector_pretrain_mode)
            and (not config_pretrain_mode)
            and (not bool(freeze_selector))
            and policy_scope_l != "cfg"
            and float(selector_bc_coef) > 0.0
            and int(self.cfg.selector_aux_epochs) > 0
        ):
            for _ in range(int(self.cfg.selector_aux_epochs)):
                idx = torch.randperm(n, device=self.device)
                for start in range(0, n, bs):
                    batch_idx = idx[start:start + bs]
                    b_states = states[batch_idx]
                    b_sel_targets = selector_targets[batch_idx]
                    b_sel_soft_targets = selector_soft_targets[batch_idx]
                    valid_mask = b_sel_targets >= 0
                    if not bool(valid_mask.any().item()):
                        continue
                    _, selector_logits, _, _ = self.net.mixed_base(b_states, value_mode=value_mode)
                    selector_logits = selector_logits[valid_mask]
                    hard_targets = b_sel_targets[valid_mask]
                    soft_targets = b_sel_soft_targets[valid_mask]
                    pred_probs = F.softmax(selector_logits, dim=-1)
                    pred_targets = torch.argmax(selector_logits, dim=-1)
                    pred_conf = torch.max(pred_probs, dim=-1).values
                    hard_only_mask = pred_targets != hard_targets
                    uncertain_mask = pred_conf < 0.62
                    keep_mask = hard_only_mask | uncertain_mask
                    if bool(keep_mask.any().item()):
                        selector_logits = selector_logits[keep_mask]
                        hard_targets = hard_targets[keep_mask]
                        soft_targets = soft_targets[keep_mask]
                    loss_sel_aux = self._selector_supervised_loss(
                        selector_logits=selector_logits,
                        hard_targets=hard_targets,
                        soft_targets=soft_targets,
                    )
                    selector_entropy_aux = Categorical(logits=selector_logits).entropy().mean()
                    aux_loss = (
                        float(selector_bc_coef)
                        * float(self.cfg.selector_aux_coef)
                        * float(selector_aux_scale)
                        * loss_sel_aux
                        - float(self.cfg.selector_aux_entropy_coef) * selector_entropy_aux
                    )
                    self.opt.zero_grad(set_to_none=True)
                    if not bool(aux_loss.requires_grad):
                        continue
                    aux_loss.backward()
                    if self.mixed_selector_cfg:
                        self._scale_module_grads(self.net.selector_head, float(selector_grad_scale))
                        self._scale_module_grads(self.net.ref_head, float(selector_grad_scale))
                    nn.utils.clip_grad_norm_(self.net.parameters(), float(self.cfg.max_grad_norm))
                    self.opt.step()
                    loss_sel_aux_sum += float(loss_sel_aux.item())
                    aux_steps += 1
        for module, _ in frozen_modules:
            self._set_requires_grad(module, True)
        for group, prev_lr in zip(self.opt.param_groups, prev_lrs):
            group["lr"] = prev_lr
        steps = max(1, steps)
        return {
            "loss": loss_sum / steps,
            "loss_pi": loss_pi_sum / steps,
            "loss_vf": loss_vf_sum / steps,
            "entropy": ent_sum / steps,
            "loss_sel": loss_sel_sum / steps,
            "loss_sel_aux": 0.0 if aux_steps == 0 else (loss_sel_aux_sum / max(1, aux_steps)),
            "loss_ref_order": loss_ref_order_sum / steps,
            "loss_ref_anchor": loss_ref_anchor_sum / steps,
            "loss_cfg_ref": loss_cfg_ref_sum / steps,
            "loss_cfg_goal": loss_cfg_goal_sum / steps,
            "loss_req_align": loss_req_align_sum / steps,
            "loss_sel_pref_guard": loss_sel_pref_guard_sum / steps,
            "loss_sel_urg_overselect": loss_sel_urg_overselect_sum / steps,
            "loss_sel_collapse": loss_sel_collapse_sum / steps,
            "loss_sel_anchor_kl": loss_sel_anchor_kl_sum / steps,
            "loss_cfg_anchor": loss_cfg_anchor_sum / steps,
            "update_mode": str(update_mode),
            "policy_scope": str(policy_scope_l),
        }

    def save(self, path: str) -> None:
        torch.save({"model": self.net.state_dict(), "cfg": self.cfg.__dict__}, path)

    def load(self, path: str, strict: bool = True, allow_partial: bool = False) -> None:
        ckpt = torch.load(path, map_location=self.device)
        state = ckpt.get("model", ckpt)
        if not bool(allow_partial):
            self.net.load_state_dict(state, strict=strict)
            return
        current = self.net.state_dict()
        matched = {
            key: value
            for key, value in state.items()
            if key in current and tuple(current[key].shape) == tuple(value.shape)
        }
        current.update(matched)
        self.net.load_state_dict(current, strict=False)

