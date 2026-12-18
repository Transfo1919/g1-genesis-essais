from pathlib import Path
from typing import Any, cast

import torch

import gs_env.sim.envs as gs_envs
from gs_agent.algos.ppo import PPO
from gs_agent.algos.config.schema import PPOArgs
from gs_agent.utils.policy_loader import load_latest_model
from gs_agent.wrappers.gs_env_wrapper import GenesisEnvWrapper
from gs_env.sim.envs.config.schema import MotionEnvArgs
from gs_env.sim.scenes.config.registry import SceneArgsRegistry
from gs_env.sim.robots.config.registry import DRArgsRegistry
from utils import yaml_to_config

EXP_DIR = "logs/kompa_v2/20260909_161520"
CKPT_PATH = Path(EXP_DIR) / "checkpoints" / "checkpoint_19800.pt"
MOTION_FILE = "assets/motion/motion_kompa.yaml"
VIDEO_PATH = "kompa_eval_v2.mp4"
N_STEPS = 1100

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

env_args = yaml_to_config(Path(EXP_DIR) / "configs" / "env_args.yaml", MotionEnvArgs)
env_args = env_args.model_copy(update={"motion_file": MOTION_FILE})
env_args = env_args.model_copy(update={"obs_noises": {}})
env_args = cast(MotionEnvArgs, env_args).model_copy(
    update={"scene_args": SceneArgsRegistry["flat_scene_legged"]}
)
robot_args = env_args.robot_args.model_copy(
    update={"dr_args": DRArgsRegistry["no_randomization"]}
)
env_args = env_args.model_copy(update={"robot_args": robot_args})

env_class = getattr(gs_envs, env_args.env_name)
env = env_class(
    args=env_args,
    num_envs=1,
    show_viewer=False,
    device=device,
    eval_mode=True,
)
wrapped_env = GenesisEnvWrapper(env, device=device)

obs_batch, _ = wrapped_env.get_observations()
sample_obs = obs_batch[:1]

algo_cfg = yaml_to_config(Path(EXP_DIR) / "configs" / "algo_cfg.yaml", PPOArgs)
algorithm = PPO(env=wrapped_env, cfg=algo_cfg, device=device)
algorithm.load(CKPT_PATH, load_optimizer=False)
inference_policy = algorithm.get_inference_policy()


class DeterministicWrapper(torch.nn.Module):
    def __init__(self, policy: Any) -> None:
        super().__init__()
        self.policy = policy

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        action, _ = self.policy(obs, deterministic=True)
        return action


traced_policy = torch.jit.trace(DeterministicWrapper(inference_policy), sample_obs)

print("Démarrage de l'enregistrement vidéo...")
env.start_rendering(save_video=True, video_path=VIDEO_PATH, video_fps=50)

wrapped_env.reset()
obs, _ = wrapped_env.get_observations()
for i in range(N_STEPS):
    with torch.no_grad():
        action = traced_policy(obs)
    obs, _, terminated, truncated, _ = wrapped_env.step(action)
    if i % 100 == 0:
        print(f"Step {i}/{N_STEPS}", end="\r", flush=True)

env.stop_rendering(save_video=True, video_path=VIDEO_PATH)
print(f"\nTerminé. Vidéo sauvegardée : {VIDEO_PATH}")
