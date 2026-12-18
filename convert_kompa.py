import os
import pickle
from pathlib import Path

import numpy as np
import torch
import yaml

import gs_env.sim.envs as gs_envs
from gs_env.sim.envs.config.registry import EnvArgsRegistry

SRC_PKL = "assets/optitrack_raw/waist_kompa_pelvis_rot5.pkl"
OUT_DIR = Path("assets/motion/custom")
os.makedirs(OUT_DIR, exist_ok=True)

with open(SRC_PKL, "rb") as f:
    src = pickle.load(f)

fps = src["fps"]
root_pos = src["root_pos"]
root_rot_raw = src["root_rot"]
dof_pos = src["dof_pos"]
n_frames = dof_pos.shape[0]

print(f"Mouvement source : {n_frames} frames à {fps} FPS")

EXTRA_YAW_DEG = 135.0
theta = np.radians(EXTRA_YAW_DEG)
extra_yaw = np.array([np.cos(theta / 2), 0.0, 0.0, np.sin(theta / 2)], dtype=np.float64)


def quat_mul_np(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])


root_rot = np.zeros_like(root_rot_raw)
for i in range(n_frames):
    raw = root_rot_raw[i]
    wxyz = np.array([raw[3], raw[0], raw[1], raw[2]])
    root_rot[i] = quat_mul_np(extra_yaw, wxyz)

env_args = EnvArgsRegistry["g1_motion"]
env = gs_envs.MotionEnv(
    args=env_args,
    num_envs=1,
    show_viewer=False,
    device=torch.device("cpu"),
    eval_mode=True,
)
env.reset()

dof_names = env.dof_names
all_robot_link_names = [link.name for link in env.robot.robot.links]
foot_links_idx = env.robot.foot_links_idx

link_pos_list = []
link_quat_list = []
foot_contact_list = []

FOOT_CONTACT_HEIGHT_THRESHOLD = 0.03

for i in range(n_frames):
    pos_t = torch.tensor(root_pos[i], dtype=torch.float32).unsqueeze(0)
    quat_t = torch.tensor(root_rot[i], dtype=torch.float32).unsqueeze(0)
    dof_t = torch.tensor(dof_pos[i], dtype=torch.float32).unsqueeze(0)

    env.robot.set_state(pos=pos_t, quat=quat_t, dof_pos=dof_t)
    env.update_buffers()

    link_pos_list.append(env.link_positions[0].clone())
    link_quat_list.append(env.link_quaternions[0].clone())

    foot_pos = env.link_positions[0, foot_links_idx, :]
    contact = (foot_pos[:, 2] < FOOT_CONTACT_HEIGHT_THRESHOLD).float()
    foot_contact_list.append(contact)

    if i % 100 == 0:
        print(f"Frame {i}/{n_frames}", end="\r", flush=True)

motion_data = {
    "fps": fps,
    "link_names": all_robot_link_names,
    "dof_names": dof_names,
    "pos": root_pos.astype(np.float32),
    "quat": root_rot.astype(np.float32),
    "dof_pos": dof_pos.astype(np.float32),
    "link_pos": torch.stack(link_pos_list).numpy(),
    "link_quat": torch.stack(link_quat_list).numpy(),
    "foot_contact": torch.stack(foot_contact_list).numpy(),
}

out_file = OUT_DIR / "waist_kompa_pelvis_rot5.pkl"
with open(out_file, "wb") as f:
    pickle.dump(motion_data, f)

print(f"\nMotion convertie sauvegardée : {out_file}")

manifest = {
    "root_path": str(OUT_DIR),
    "motions": [{"file": out_file.name, "weight": 1.0}],
}
manifest_path = OUT_DIR / "custom.yaml"
with open(manifest_path, "w") as f:
    yaml.dump(manifest, f)
print(f"Manifest sauvegardé : {manifest_path}")
