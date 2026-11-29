"""
ゴム指(弾性変形)の動作確認用スクリプト(ビューアなし)

調べること
  1. モデルの規模(ボディ数・自由度・柔軟体の頂点数)
  2. 計算速度(リアルタイムで動かせるか)
  3. 全開(ctrl=1.45)と全閉(ctrl=0)での、ゴム指の変形量と接触
"""
import time
from pathlib import Path

import numpy as np
import mujoco

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "SRL_v5.xml"

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)

print("Model loaded:", MODEL_PATH)

# -------------------------------------------------
# 1. モデルの規模
# -------------------------------------------------
print("\n===== 1. モデルの規模 =====")
print(f"ボディ数 nbody = {model.nbody}")
print(f"自由度  nv    = {model.nv}   (アーム6 + 指3 + 柔軟体の頂点)")
print(f"柔軟体  nflex = {model.nflex}  頂点 {model.nflexvert}  要素 {model.nflexelem}")
print(f"拘束    neq   = {model.neq}")
print(f"積分器 = {model.opt.integrator}  (implicitfast は mjINT_IMPLICITFAST)")

act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "motor7")
c_lo, c_hi = model.actuator_ctrlrange[act_id]

flex_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, f"finger{i}_soft") for i in (1, 2, 3)]
finger_bodies = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"finger{i}") for i in (1, 2, 3)]
if min(flex_ids) < 0:
    raise ValueError("finger*_soft という名前の柔軟体が見つかりません")


def vert_slice(f):
    a = model.flex_vertadr[f]
    return slice(a, a + model.flex_vertnum[f])


def reset_and_settle(ctrl, seconds=2.0, gravity_comp=True):
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    # 変形量の基準 = 初期姿勢での、指ボディから見た頂点位置
    rest = []
    for f, b in zip(flex_ids, finger_bodies):
        x = data.flexvert_xpos[vert_slice(f)].copy()
        R = data.xmat[b].reshape(3, 3)
        rest.append((x - data.xpos[b]) @ R)
    data.ctrl[act_id] = ctrl
    n = int(seconds / model.opt.timestep)
    for _ in range(n):
        if gravity_comp:
            data.qfrc_applied[:] = data.qfrc_bias
        mujoco.mj_step(model, data)
    return rest


def deformation(rest):
    """各指のゴム部の変形量[mm](剛体として動いた場合の位置からのずれ)"""
    out = []
    for r, f, b in zip(rest, flex_ids, finger_bodies):
        R = data.xmat[b].reshape(3, 3)
        ideal = data.xpos[b] + r @ R.T
        dev = np.linalg.norm(data.flexvert_xpos[vert_slice(f)] - ideal, axis=1) * 1000.0
        out.append((dev.mean(), dev.max()))
    return out


def tip_distance():
    tips = [data.flexvert_xpos[vert_slice(f)][-9:].mean(axis=0) for f in flex_ids]   # 最後の層 = 先端
    return np.linalg.norm(tips[0] - tips[1]) * 1000.0


def finger_contacts():
    pairs = {}
    for k in range(data.ncon):
        c = data.contact[k]
        names = []
        for side in (0, 1):
            g = c.geom[side] if hasattr(c, "geom") else (c.geom1 if side == 0 else c.geom2)
            fl = c.flex[side] if hasattr(c, "flex") else -1
            if g >= 0:
                names.append("geom:" + str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g)))
            elif fl >= 0:
                names.append("flex:" + str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_FLEX, fl)))
            else:
                names.append("?")
        key = " - ".join(names)
        pairs[key] = pairs.get(key, 0) + 1
    return pairs


# -------------------------------------------------
# 2. 計算速度
# -------------------------------------------------
print("\n===== 2. 計算速度 =====")
mujoco.mj_resetData(model, data)
mujoco.mj_forward(model, data)
n = 500
t0 = time.perf_counter()
for _ in range(n):
    data.qfrc_applied[:] = data.qfrc_bias
    mujoco.mj_step(model, data)
dt_wall = time.perf_counter() - t0
sim_time = n * model.opt.timestep
print(f"{n}ステップ({sim_time:.2f}秒分)の計算に {dt_wall:.2f}秒 → リアルタイム比 {sim_time / dt_wall:.2f}倍")
print("   (1.0倍以上ならビューアでリアルタイム表示できる。下回るなら generate_soft_finger.py の")
print("    メッシュを粗くする: N_CYL を減らす / 逆に細かくしたいなら N_CROSS を増やす)")

# -------------------------------------------------
# 3. 全開・全閉での変形と接触
# -------------------------------------------------
print("\n===== 3. ゴム指の変形と接触 =====")
for label, ctrl in (("全開 ctrl=1.45", c_hi), ("全閉 ctrl=0", c_lo)):
    rest = reset_and_settle(ctrl)
    d = deformation(rest)
    print(f"\n[{label}]  q1 = {data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'joint_finger1')]]:.3f} rad")
    print("  指先中心間距離(指1-指2) = %.1f mm" % tip_distance())
    for i, (mean, mx) in enumerate(d, start=1):
        print(f"  指{i}: 変形量 平均 {mean:.2f} mm / 最大 {mx:.2f} mm")
    pairs = finger_contacts()
    print("  接触:", "なし" if not pairs else "")
    for k, v in pairs.items():
        print(f"     {k}  x{v}")

print("\n===== 期待される結果 =====")
print("全開: 変形量はほぼ0mm、接触なし(重力補償があるので自重でも変形しない)")
print("全閉: 指先同士が触れて、flex:finger1_soft - flex:finger2_soft などの接触が出る。")
print("      変形量が数mm出れば、ゴム指が押されて変形している")