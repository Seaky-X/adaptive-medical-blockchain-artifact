# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from chain.controller_core import ControllerContext, ControllerCore
from env.blockchain_env import BlockchainEnv
from rl.ppo import PPOAgent, PPOConfig


@dataclass
class PolicyControllerDecision:
    context: ControllerContext
    action: np.ndarray
    value: float
    decoded: Dict[str, Any]
    metadata: Dict[str, Any]


class PolicyController:
    """Off-chain controller that loads a PPO checkpoint and emits chain actions."""

    def __init__(
        self,
        env: BlockchainEnv,
        checkpoint_path: str,
        device: str = "cpu",
        allow_partial_load: bool = False,
    ):
        self.env = env
        self.core = ControllerCore(env)
        self.agent = PPOAgent(
            state_dim=int(env.state_dim),
            action_dim=int(env.action_dim),
            cond_dim=int(env.cond_dim),
            cfg=PPOConfig(device=str(device)),
        )
        self.agent.load(
            str(checkpoint_path),
            strict=not bool(allow_partial_load),
            allow_partial=bool(allow_partial_load),
        )

    def decide(
        self,
        *,
        deterministic: bool = True,
        now_round: Optional[int] = None,
        rho: Optional[float] = None,
        selector_idx: Optional[int] = None,
    ) -> PolicyControllerDecision:
        context = self.core.observe(now_round=now_round, rho=rho)
        if selector_idx is not None:
            action, _, value, metadata = self.agent.act_with_selector_metadata(
                context.observation,
                selector_idx=int(selector_idx),
            )
        elif deterministic:
            action, value, metadata = self.agent.act_deterministic_with_metadata(context.observation)
        else:
            action, _, value, metadata = self.agent.act_with_metadata(context.observation)
        decoded = self.core.decode_action(action, context, policy_meta=metadata)
        return PolicyControllerDecision(
            context=context,
            action=np.asarray(action, dtype=np.float32),
            value=float(value),
            decoded=decoded,
            metadata=dict(metadata or {}),
        )

