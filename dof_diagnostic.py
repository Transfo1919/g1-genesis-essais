import time

import cv2
import numpy as np
import genesis as gs

gs.init(backend=gs.gpu)

scene = gs.Scene(
    show_viewer=False,
    sim_options=gs.options.SimOptions(dt=0.02, gravity=(0, 0, 0)),
)

plane = scene.add_entity(gs.morphs.Plane())

g1 = scene.add_entity(
    gs.morphs.URDF(
        file="unitree_ros/robots/g1_description/g1_29dof.urdf",
        pos=(0, 0, 0.85),
        fixed=True,
    ),
)

cam = scene.add_camera(
    res=(960, 720),
    pos=(2.2, 2.2, 1.3),
    lookat=(0, 0, 0.85),
    fov=45,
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
n_dof = len(all_dof_idx)

video_writer = cv2.VideoWriter(
    "dof_diagnostic.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    30,
    (960, 720),
)

FRAMES_PER_JOINT = 45

for col in range(n_dof):
    target = np.zeros(n_dof, dtype=np.float32)
    for frame in range(FRAMES_PER_JOINT):
        angle = 0.6 * np.sin(2 * np.pi * frame / FRAMES_PER_JOINT)
        target[col] = angle
        g1.set_dofs_position(target, all_dof_idx)
        scene.step()

        rgb, _, _, _ = cam.render(rgb=True)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        label = f"col {col}: {joint_names[col]}"
        cv2.putText(bgr, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        video_writer.write(bgr)

    print(f"Colonne {col}/{n_dof} ({joint_names[col]}) terminée", end="\r", flush=True)

video_writer.release()
print(f"\nDiagnostic terminé : dof_diagnostic.mp4")
