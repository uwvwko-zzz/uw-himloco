
from .base.legged_robot import LeggedRobot






from .go2.go2 import Go2
from .go2.go2_config_baseline import Go2BaseCfg, Go2BaseCfgPPO
from .dog import DogBackflip, DogBackflipCfg, DogBackflipCfgPPO
from .go2_frontflip import Go2Frontflip, Go2FrontflipCfg, Go2FrontflipCfgPPO
from .go2_sit import (Go2BipedStand, Go2BipedStandCfg, Go2BipedStandCfgPPO,
                       Go2BipedCycle, Go2BipedCycleCfg, Go2BipedCycleCfgPPO)
from .go2_stand import (Go2Stand, Go2StandCfg, Go2StandBalanceCfg, Go2StandTrackCfg,
                        Go2StandCycleCfg, Go2StandStaticCycleCfg, Go2StandCfgPPO)



from legged_gym.utils.task_registry import task_registry


task_registry.register("go2", Go2, Go2BaseCfg(), Go2BaseCfgPPO())
task_registry.register(
    "go2_biped_stand",
    Go2BipedStand,
    Go2BipedStandCfg(),
    Go2BipedStandCfgPPO(),
)
task_registry.register(
    "go2_biped_cycle",
    Go2BipedCycle,
    Go2BipedCycleCfg(),
    Go2BipedCycleCfgPPO(),
)
task_registry.register(
    "go2_sit",
    Go2BipedCycle,
    Go2BipedCycleCfg(),
    Go2BipedCycleCfgPPO(),
)
task_registry.register(
    "go2_stand",
    Go2Stand,
    Go2StandStaticCycleCfg(),
    Go2StandCfgPPO(),
)
task_registry.register(
    "go2_stand_balance",
    Go2Stand,
    Go2StandBalanceCfg(),
    Go2StandCfgPPO(),
)
task_registry.register(
    "go2_stand_track",
    Go2Stand,
    Go2StandTrackCfg(),
    Go2StandCfgPPO(),
)
task_registry.register(
    "go2_stand_cycle",
    Go2Stand,
    Go2StandCycleCfg(),
    Go2StandCfgPPO(),
)
task_registry.register(
    "dog_backflip",
    DogBackflip,
    DogBackflipCfg(),
    DogBackflipCfgPPO(),
)
task_registry.register(
    "dog",
    DogBackflip,
    DogBackflipCfg(),
    DogBackflipCfgPPO(),
)
task_registry.register(
    "go2_frontflip",
    Go2Frontflip,
    Go2FrontflipCfg(),
    Go2FrontflipCfgPPO(),
)

# Keep 10f on its original locomotion framework.
from legged_gym.envs.ten_f.ten_f_config import TenFRoughCfg, TenFRoughCfgPPO
from legged_gym.envs.ten_f.ten_f_robot import TenFRobot
from legged_gym.ten_f_compat import utils as _ten_f_utils
from legged_gym.ten_f_compat.utils.task_registry import TaskRegistry as _TenFTaskRegistry

task_registry.register("10f", TenFRobot, TenFRoughCfg(), TenFRoughCfgPPO())
_ten_f_registry = _ten_f_utils.task_registry
_ten_f_registry.register("10f", TenFRobot, task_registry.env_cfgs["10f"], task_registry.train_cfgs["10f"])
_server_make_env = task_registry.make_env

def _make_env_with_ten_f(name, args=None, env_cfg=None):
    if name == "10f":
        return _ten_f_registry.make_env(name, args=args, env_cfg=env_cfg)
    return _server_make_env(name, args=args, env_cfg=env_cfg)

def _make_ten_f_runner(env, name=None, args=None, train_cfg=None, log_root="default"):
    if not isinstance(env, TenFRobot):
        raise ValueError("Use the server train.py entry point for backflip/stand tasks")
    return _ten_f_registry.make_alg_runner(env, name=name, args=args, train_cfg=train_cfg, log_root=log_root)

task_registry.make_env = _make_env_with_ten_f
task_registry.make_alg_runner = _make_ten_f_runner
