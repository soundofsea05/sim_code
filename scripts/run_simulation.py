import time
from pathlib import Path

import numpy as np
import mujoco
import mujoco.viewer

PROJECT_DIR = Path(__file__).resolve().parent.parent

# 読み込むモデル
#   SRL_v4.xml : 剛体の指
#   SRL_v5.xml / SRL_v5_light.xml : 弾性体(flex)のゴム指
#   SRL_v6.xml : 骨 + ばね付きパッドのゴム指(接地面を再現)
MODEL_NAME = "SRL_v4_equal6.xml"
MODEL_PATH = PROJECT_DIR / "models" / MODEL_NAME

# 重力補償の ON/OFF
#   True : 重力を打ち消すので、目標角度どおりの姿勢で止まる
#   False: 位置サーボだけなので、腕が重力でたるむ
GRAVITY_COMPENSATION = True

# グリッパーの開閉デモ(True にすると motor7 を約6秒周期で全閉⇔全開に動かす。
# True の間は、ビューアのスライダーで motor7 を動かしても上書きされる)
GRIPPER_DEMO = False

# 試験用の球を手先に置く(True にすると、指を全開にした状態から始まり、
# 手先の位置に球が浮かぶ。motor7 のスライダーを下げて閉じると球を掴める)
ADD_BALL = False
BALL_RADIUS = 0.03        # 球の半径 [m]
BALL_MASS = 0.2           # 球の質量 [kg]
BALL_GRAVITY_COMP = True  # True: 球の重力を打ち消して浮かせる(接地面だけを見る) / False: 球が重力で落ちる
                          # (GRAVITY_COMPENSATION が False のときは、この設定に関係なく球は落ちる)

# -------------------------------------------------
# モデルの読み込み
# -------------------------------------------------
if ADD_BALL:
    base_model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    base_data = mujoco.MjData(base_model)
    mujoco.mj_forward(base_model, base_data)
    tip = base_data.site_xpos[mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_SITE, "gripper_tip")]
    ball_xml = f'''
        <body name="ball_body" pos="{tip[0]:.5f} {tip[1]:.5f} {tip[2]:.5f}">
            <freejoint name="ball_free"/>
            <geom name="ball" type="sphere" size="{BALL_RADIUS}" mass="{BALL_MASS}"
                  friction="1 0.005 0.0001" rgba="0.2 0.5 0.9 1"/>
        </body>
'''
    xml = MODEL_PATH.read_text(encoding="utf-8").replace("</worldbody>", ball_xml + "    </worldbody>", 1)
    model = mujoco.MjModel.from_xml_string(xml)
else:
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))

data = mujoco.MjData(model)

print("Model loaded:", MODEL_PATH)
print("Number of joints:", model.njnt)
print("Number of actuators:", model.nu)

gripper_act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "motor7")
gripper_lo, gripper_hi = model.actuator_ctrlrange[gripper_act_id]

# 球を置く場合は、指を全開にした状態から始める(閉じた指と球が重ならないように)
ball_dof = None
if ADD_BALL:
    ball_dof = model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")]   # 球の6自由度の先頭
    for i in (1, 2, 3):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint_finger{i}")
        data.qpos[model.jnt_qposadr[jid]] = gripper_hi
    data.ctrl[gripper_act_id] = gripper_hi

# qfrc_bias(重力などの力)を最初のステップから使えるよう、一度計算しておく
mujoco.mj_forward(model, data)

with mujoco.viewer.launch_passive(model, data) as viewer:

    while viewer.is_running():

        step_start = time.time()

        # グリッパー開閉デモ
        if GRIPPER_DEMO:
            phase = 0.5 + 0.5 * np.sin(2.0 * np.pi * data.time / 6.0)
            data.ctrl[gripper_act_id] = gripper_lo + (gripper_hi - gripper_lo) * phase

        # 重力補償:
        # qfrc_bias は「重力・コリオリ力など、関節にかかる力」。
        # 同じ大きさの力を qfrc_applied として加えて打ち消す。
        if GRAVITY_COMPENSATION:
            data.qfrc_applied[:] = data.qfrc_bias
            if ADD_BALL and not BALL_GRAVITY_COMP:
                data.qfrc_applied[ball_dof:ball_dof + 6] = 0.0   # 球だけは補償しない(落ちる)

        # 物理シミュレーション
        mujoco.mj_step(model, data)

        # Viewerとの同期
        viewer.sync()

        elapsed = time.time() - step_start
        remaining = model.opt.timestep - elapsed

        if remaining > 0:
            time.sleep(remaining)