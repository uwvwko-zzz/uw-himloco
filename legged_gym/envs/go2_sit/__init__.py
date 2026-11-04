"""Go2 four-foot to rear-foot stand and return task."""

from .biped_base import Go2BipedStand
from .biped_base_config import Go2BipedStandCfg, Go2BipedStandCfgPPO
from .go2_sit import Go2BipedCycle
from .go2_sit_config import Go2BipedCycleCfg, Go2BipedCycleCfgPPO

__all__ = [
    "Go2BipedStand", "Go2BipedStandCfg", "Go2BipedStandCfgPPO",
    "Go2BipedCycle", "Go2BipedCycleCfg", "Go2BipedCycleCfgPPO",
]
