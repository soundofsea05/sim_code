"""
グリッパーが閉じない原因を調べる診断スクリプト(ビューアなし)

調べること
  1. モデルが「実際に読み込んだ」指の関節範囲(range)と、motor7 の ctrl 範囲
  2. ctrl を変えて2秒待ったときの、指の実際の角度・指先同士の距離
  3. そのとき発生している接触(どのジオムとどのジオムが触れているか)
"""
from pathlib import Path

import numpy as np
import mujoco

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "SRL_v4.xml"

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)

print("Model loaded:", MODEL_PATH)


def obj_id(objtype, name):
    i = mujoco.mj_name2id(model, objtype, name)
    if i == -1:
        raise ValueError(f"not found: {name}")
    return i


finger_joints = [obj_id(mujoco.mjtObj.mjOBJ_JOINT, f"joint_finger{i}") for i in (1, 2, 3)]
tip_geoms = [obj_id(mujoco.mjtObj.mjOBJ_GEOM, f"finger{i}_tip") for i in (1, 2, 3)]
act_id = obj_id(mujoco.mjtObj.mjOBJ_ACTUATOR, "motor7")

# -------------------------------------------------
# 1. モデルが実際に読み込んだ設定
# -------------------------------------------------
print("\n===== 1. 読み込まれた設定 =====")
for j in finger_joints:
    lo, hi = model.jnt_range[j]
    limited = bool(model.jnt_limited[j])
    print(f"{mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j):14s} "
          f"limited={limited}  range = [{lo:.3f}, {hi:.3f}] rad")

c_lo, c_hi = model.actuator_ctrlrange[act_id]
print(f"motor7 ctrlrange = [{c_lo:.3f}, {c_hi:.3f}]  "
      f"ctrllimited={bool(model.actuator_ctrllimited[act_id])}")
print(f"motor7 kp = {model.actuator_gainprm[act_id][0]:.4f}  "
      f"kv = {-model.actuator_biasprm[act_id][2]:.4f}")
print(f"contact exclude の数 = {model.nexclude}")
print(f"equality の数 = {model.neq}")

# -------------------------------------------------
# 2. ctrl を変えて静止させ、実際の角度・距離・接触を見る
# -------------------------------------------------
print("\n===== 2. ctrl を変えたときの実際の挙動 (各2秒) =====")
print("ctrl指令  有効ctrl   q1       q2       q3     指先中心間距離[mm]  指先の隙間[mm]")

reports = []
for ctrl in [0.36, 0.0, -0.25, -0.5, -0.86, -2.0]:

    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    data.ctrl[act_id] = ctrl

    for _ in range(int(2.0 / model.opt.timestep)):
        data.qfrc_applied[:] = data.qfrc_bias      # 重力補償(run_simulation.py と同じ)
        mujoco.mj_step(model, data)

    q = [data.qpos[model.jnt_qposadr[j]] for j in finger_joints]
    tips = [data.geom_xpos[g].copy() for g in tip_geoms]
    sep = np.linalg.norm(tips[0] - tips[1]) * 1000.0
    gap = sep - 43.0
    eff = float(np.clip(ctrl, c_lo, c_hi))

    print(f"{ctrl:7.2f}  {eff:8.2f}  {q[0]:7.3f}  {q[1]:7.3f}  {q[2]:7.3f}   {sep:12.1f}      {gap:10.1f}")

    pairs = set()
    for k in range(data.ncon):
        c = data.contact[k]
        n1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1)
        n2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2)
        if (n1 and "finger" in n1) or (n2 and "finger" in n2):
            pairs.add(f"{n1} - {n2} (dist={c.dist * 1000:.1f}mm)")
    reports.append((ctrl, q[0], sorted(pairs)))

print("\n===== 3. 指に関わる接触 =====")
for ctrl, q1, pairs in reports:
    print(f"ctrl={ctrl:6.2f} (q1={q1:.3f}): " + ("なし" if not pairs else ""))
    for p in pairs:
        print("    ", p)

# -------------------------------------------------
# 4. 自動判定
# -------------------------------------------------
print("\n===== 4. 判定 =====")
q_closed = reports[-1][1]
lo = model.jnt_range[finger_joints[0]][0]
if lo > -0.8:
    print(f"[原因候補A] 指の関節範囲(range)の下限が {lo:.2f} rad しかない。")
    print("            ctrl をいくら下げても、指はこの角度で止まる。")
    print("            → XML の joint_finger1〜3 の range を -0.95 などに広げる。")
elif q_closed > -0.7:
    print(f"[原因候補B/C] range は十分広いのに、指が q1={q_closed:.3f} で止まっている。")
    print("            セクション3の接触に finger と gripper_shaft / hand 側のジオムが")
    print("            出ていれば、指が軸にぶつかっている。出ていなければ、駆動か同期の問題。")
else:
    print(f"指は q1={q_closed:.3f} まで閉じている。セクション3で指同士の接触が出ていれば正常。")
print("(期待される値: ctrl=-0.86 で q≒-0.78〜-0.86、指先の隙間≒0〜8mm、指同士の接触あり)")