"""Paper-aligned core utilities for Behavior-Contrastive OPD."""

from .editing import BehaviorEvent, CandidateEdit, build_matched_edit
from .rewards import (
    CandidateScore,
    RolloutReward,
    behavior_contrast,
    build_group_rewards,
    set_behavior_score,
)

__all__ = [
    "BehaviorEvent",
    "CandidateEdit",
    "CandidateScore",
    "RolloutReward",
    "behavior_contrast",
    "build_group_rewards",
    "build_matched_edit",
    "set_behavior_score",
]

