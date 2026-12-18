import pickle

import cv2
import numpy as np
import genesis as gs

with open("../motions/waist_kompa_pelvis_rot5.pkl", "rb") as f:
    motion = pickle.load(f)

fps = motion["fps"]
root_pos = motion["root_pos"]
root_rot = motion["root_rot"]
dof_pos = motion["dof_pos"]
n_frames = dof_pos.shape[0]

print(f"Mouvement chargé : {n_frames} frames à {fps} FPS ({n_frames/fps:.1f}s)")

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


gs.init(backend=gs.gpu)

scene = gs.Scene(
    show_viewer=False,
    sim_options=gs.options.SimOptions(dt=1.0 / fps, gravity=(0, 0, -9.81)),
)

plane = scene.add_entity(gs.morphs.Plane())

g1 = scene.add_entity(
    gs.morphs.URDF(
        file="../unitree_ros/robots/g1_description/g1_29dof.urdf",
        pos=(0, 0, 0.79),
    ),
)

cam = scene.add_camera(
    res=(960, 720),
    pos=(2.5, 2.5, 1.8),
    lookat=(0, 0, 0.9),
    fov=40,
    GUI=False,
)

scene.build()

joint_names = [j.name for j in g1.joints if j.name != "root_joint"]


def get_dof_idx(names):
    idx = []
    for n in names:
        i = g1.get_joint(n).dofs_idx_local
        if isinstance(i, (list, tuple)):
            idx.extend(i)
        else:
            idx.append(i)
    return idx


all_dof_idx = get_dof_idx(joint_names)

video_writer = cv2.VideoWriter(
    "raw_replay.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (960, 720),
)

for frame_idx in range(n_frames):
    g1.set_dofs_position(dof_pos[frame_idx].astype(np.float32), all_dof_idx)

    pos = root_pos[frame_idx].astype(np.float32)
    raw_quat = root_rot[frame_idx].astype(np.float32)
    quat_wxyz = np.array([raw_quat[3], raw_quat[0], raw_quat[1], raw_quat[2]], dtype=np.float32)
    corrected_quat = quat_mul_np(extra_yaw, quat_wxyz).astype(np.float32)

    g1.set_pos(pos)
    g1.set_quat(corrected_quat)

    scene.step()

    rgb, _, _, _ = cam.render(rgb=True)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    video_writer.write(bgr)

    if frame_idx % 50 == 0:
        print(f"Frame {frame_idx}/{n_frames}", end="\r", flush=True)

video_writer.release()
print(f"\nVidéo brute (sans RL) sauvegardée : raw_replay.mp4")
