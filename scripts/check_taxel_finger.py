"""
ゴム指(パッド方式)で球を掴んだときの「接地面」を調べるスクリプト(ビューアなし)

流れ:
  1. 指を全開にして、手先の位置に球を置く(球は重力補償で浮かせる。接地面だけを見るため)
  2. 指をゆっくり閉じていき、一定時間ごとに接地面の情報を表示する
       ・接触しているパッドの数 → 接地面積の概算
       ・パッドの沈み込み量(骨に当たるまでの余裕)
       ・パッドにかかる力
"""
import re
from pathlib import Path

import numpy as np
import mujoco

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "SRL_v6.xml"

# --- 試験条件 ------------------------------------------------------
BALL_RADIUS = 0.03        # 球の半径 [m]  (Φ60)
BALL_MASS = 0.2           # 球の質量 [kg]
BALL_HOVER = True         # True: 球の重力を打ち消して浮かせる(接地面だけを見る) / False: 球が重力で落ちる
CLOSE_RATE = 0.35         # 閉じる速さ [rad/s]
CTRL_HOLD = 0.35          # 閉じる目標(ctrl)。Φ60の球なら 約0.55 で触れ始め、0.35 で約8mmへこむ
HOLD_TIME = 2.0           # 目標に着いてから保持する時間 [s]
PAD_AREA = 70e-6          # パッド1個が担当する面積 [m^2] (generate_taxel_finger.py が出力した概算値)
STROKE = 0.014            # パッドの沈み込みの限界 [m]

# ------------------------------------------------------------------
# 手先の位置を調べて、そこに球を置いたモデルを作る
# ------------------------------------------------------------------
base_model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
base_data = mujoco.MjData(base_model)
mujoco.mj_forward(base_model, base_data)
tip_id = mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_SITE, "gripper_tip")
tip = base_data.site_xpos[tip_id]

ball_xml = f'''
        <body name="ball_body" pos="{tip[0]:.5f} {tip[1]:.5f} {tip[2]:.5f}">
            <freejoint name="ball_free"/>
            <geom name="ball" type="sphere" size="{BALL_RADIUS}" mass="{BALL_MASS}"
                  friction="1 0.005 0.0001" rgba="0.2 0.5 0.9 1"/>
        </body>
'''
xml = MODEL_PATH.read_text(encoding="utf-8").replace("</worldbody>", ball_xml + "    </worldbody>", 1)
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)

print("Model loaded:", MODEL_PATH, "(+ ball)")
print(f"自由度 nv = {model.nv}  /  球: 半径 {BALL_RADIUS * 1000:.0f} mm, 質量 {BALL_MASS} kg, 位置 {np.round(tip, 3)}")

# ------------------------------------------------------------------
# ID の準備
# ------------------------------------------------------------------
act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "motor7")
c_lo, c_hi = model.actuator_ctrlrange[act_id]
ball_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball")
ball_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball_body")
finger_joints = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint_finger{i}") for i in (1, 2, 3)]
ball_dof = model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")]   # 球の6自由度の先頭

pad_re = re.compile(r"finger(\d)_pad(\d+)$")
pad_joint = {}      # (指, パッド番号) -> 関節ID
for j in range(model.njnt):
    nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
    m = re.match(r"finger(\d)_pad(\d+)_j$", nm or "")
    if m:
        pad_joint[(int(m.group(1)), int(m.group(2)))] = j
print(f"パッド数 = {len(pad_joint)} (3本の合計)")

# ------------------------------------------------------------------
# 初期状態: 指を全開にする
# ------------------------------------------------------------------
mujoco.mj_resetData(model, data)
for j in finger_joints:
    data.qpos[model.jnt_qposadr[j]] = c_hi
data.ctrl[act_id] = c_hi
mujoco.mj_forward(model, data)
ball0 = data.xpos[ball_body].copy()


def contact_info():
    """球と接触しているパッドごとの法線力[N]"""
    forces = {}
    f6 = np.zeros(6)
    for k in range(data.ncon):
        c = data.contact[k]
        g1, g2 = c.geom[0], c.geom[1]
        if ball_geom not in (g1, g2):
            continue
        other = g2 if g1 == ball_geom else g1
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other)
        m = pad_re.match(nm or "")
        if not m:
            continue
        mujoco.mj_contactForce(model, data, k, f6)
        key = (int(m.group(1)), int(m.group(2)))
        forces[key] = forces.get(key, 0.0) + abs(f6[0])
    return forces


def indentation(key):
    j = pad_joint[key]
    return data.qpos[model.jnt_qposadr[j]]


# ------------------------------------------------------------------
# 指を閉じていく
# ------------------------------------------------------------------
print("\n時刻   ctrl   q1     接触パッド数(指1/2/3)  接地面積[mm2]  最大沈み[mm]  合計力[N]  球の移動[mm]")
settle_t = 0.5
total_t = settle_t + (c_hi - CTRL_HOLD) / CLOSE_RATE + HOLD_TIME
t_report = 0.0
n_steps = int(total_t / model.opt.timestep)
last = None
for step in range(n_steps):
    t = data.time
    ctrl = c_hi if t < settle_t else max(CTRL_HOLD, c_hi - CLOSE_RATE * (t - settle_t))
    data.ctrl[act_id] = ctrl
    data.qfrc_applied[:] = data.qfrc_bias           # 重力補償(アーム・指・パッド・球の全自由度)
    if not BALL_HOVER:
        data.qfrc_applied[ball_dof:ball_dof + 6] = 0.0   # 球だけは補償しない(落ちる)
    mujoco.mj_step(model, data)

    if data.time >= t_report:
        t_report += 0.25
        forces = contact_info()
        per_finger = [sum(1 for (i, _) in forces if i == f) for f in (1, 2, 3)]
        n = len(forces)
        max_ind = max((indentation(k) for k in forces), default=0.0) * 1000
        total_f = sum(forces.values())
        shift = np.linalg.norm(data.xpos[ball_body] - ball0) * 1000
        q1 = data.qpos[model.jnt_qposadr[finger_joints[0]]]
        print(f"{data.time:5.2f}  {ctrl:5.2f}  {q1:5.2f}   {n:3d} ({per_finger[0]:2d}/{per_finger[1]:2d}/{per_finger[2]:2d})"
              f"        {n * PAD_AREA * 1e6:7.0f}        {max_ind:6.1f}      {total_f:6.2f}     {shift:6.1f}")
        last = forces

# ------------------------------------------------------------------
# 最終状態の接地面の内訳
# ------------------------------------------------------------------
print("\n===== 最終状態の接地面 =====")
if not last:
    print("球に触れているパッドがありません(球の位置・大きさを確認してください)")
else:
    for f in (1, 2, 3):
        items = sorted(((k[1], indentation(k) * 1000, v) for k, v in last.items() if k[0] == f))
        print(f"指{f}: 接触パッド {len(items)} 個 → 接地面積 ≈ {len(items) * PAD_AREA * 1e6:.0f} mm2")
        for idx, ind, fn in items[:12]:
            print(f"      パッド{idx:2d}: 沈み {ind:5.1f} mm  (骨まで残り {STROKE * 1000 - ind:4.1f} mm)  力 {fn:5.2f} N")
        if len(items) > 12:
            print(f"      ... ほか {len(items) - 12} 個")
    bottomed = [k for k in last if indentation(k) > STROKE * 0.95]
    print(f"\n骨に当たる(底付き)寸前のパッド: {len(bottomed)} 個")