import time
from pathlib import Path

import mujoco
import mujoco.viewer

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "SRL_v5.xml"

# 重力補償の ON/OFF
#   True : 重力を打ち消すので、目標角度どおりの姿勢で止まる
#   False: 位置サーボだけなので、腕が重力でたるむ
GRAVITY_COMPENSATION = True

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)

print("Model loaded:", MODEL_PATH)
print("Number of joints:", model.njnt)
print("Number of actuators:", model.nu)

# qfrc_bias(重力などの力)を最初のステップから使えるよう、一度計算しておく
mujoco.mj_forward(model, data)

with mujoco.viewer.launch_passive(model, data) as viewer:

    while viewer.is_running():

        step_start = time.time()

        # 重力補償:
        # qfrc_bias は「重力・コリオリ力など、関節にかかる力」。
        # 同じ大きさの力を qfrc_applied として加えて打ち消す。
        if GRAVITY_COMPENSATION:
            data.qfrc_applied[:] = data.qfrc_bias

        # 物理シミュレーション
        mujoco.mj_step(model, data)

        # Viewerとの同期
        viewer.sync()

        elapsed = time.time() - step_start
        remaining = model.opt.timestep - elapsed

        if remaining > 0:
            time.sleep(remaining)