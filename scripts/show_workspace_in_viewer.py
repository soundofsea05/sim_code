"""
visualize_workspace.py が書き出した workspace.npz の点を、MuJoCoのビューア上に表示する。
腕を動かしながら、手先が到達できる領域との位置関係を確認できる。

使い方:  python show_workspace_in_viewer.py
"""
import time
from pathlib import Path

import numpy as np
import mujoco
import mujoco.viewer

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_NAME = "SRL_v4.1.1.xml"          # 表示するモデル(点は手先の位置なので、どのモデルでもよい)
GRAVITY_COMPENSATION = True        # 重力補償ON
NPZ_PATH = PROJECT_DIR / "workspace.npz"
MAX_POINTS = 3000                  # 表示する点の数(多いと重くなる)
POINT_RADIUS = 0.008               # 点の大きさ [m]

model = mujoco.MjModel.from_xml_path(str(PROJECT_DIR / "models" / MODEL_NAME))
data = mujoco.MjData(model)

T = np.load(NPZ_PATH)["T"]
rng = np.random.default_rng(0)
idx = rng.choice(len(T), min(len(T), MAX_POINTS), replace=False)
zmin, zmax = T[:, 2].min(), T[:, 2].max()

with mujoco.viewer.launch_passive(model, data) as viewer:
    with viewer.lock():
        scn = viewer.user_scn
        n = min(len(idx), scn.maxgeom)
        for i in range(n):
            p = T[idx[i]]
            z = (p[2] - zmin) / (zmax - zmin)                       # 高さで色分け(青:低い → 赤:高い)
            rgba = np.array([z, 0.3, 1.0 - z, 0.35], dtype=np.float32)
            mujoco.mjv_initGeom(scn.geoms[i], mujoco.mjtGeom.mjGEOM_SPHERE,
                                np.array([POINT_RADIUS, 0.0, 0.0]), p, np.eye(3).flatten(), rgba)
        scn.ngeom = n
    print(f"{n} 点を表示しています(最大 {scn.maxgeom})。ウィンドウを閉じると終了します。")

    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)