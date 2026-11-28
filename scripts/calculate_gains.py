import mujoco
import numpy as np
from pathlib import Path


# =====================================
# 1. MuJoCoモデルの読み込み
# =====================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "SRL_v4.xml"

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)

print("Model loaded:", MODEL_PATH)


# =====================================
# 2. PDゲイン計算条件
# =====================================

fn = 2.0
zeta = 1.0

wn = 2.0 * np.pi * fn

# 慣性を調べるためにランダムに作る姿勢の数
N_SAMPLES = 3000
rng = np.random.default_rng(0)  # 毎回同じ結果になるよう固定


# =====================================
# 3. 計算対象の関節
# =====================================

JOINT_NAMES = [
    "joint_shoulder_roll",
    "joint_shoulder_yaw",
    "joint_elbow_pitch",
    "joint_hand_roll",
    "joint_hand_pitch",
    "joint_hand_yaw"
]

joint_ids = []
for joint_name in JOINT_NAMES:

    # 関節IDの取得
    joint_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        joint_name
    )

    if joint_id == -1:
        raise ValueError(
            f"Joint not found: {joint_name}"
        )

    # Hinge関節か確認
    if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
        raise ValueError(
            f"Joint is not a hinge: {joint_name}"
        )

    joint_ids.append(joint_id)


# =====================================
# 4. 姿勢を指定して、各関節の等価慣性を求める関数
# =====================================

def joint_inertias(qpos):
    """指定した姿勢での、各関節まわりの等価慣性 M[i, i] を返す"""

    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)

    # MuJoCo 4.0.0形式で質量行列を密行列に変換
    M = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, M)

    return np.array([M[model.jnt_dofadr[j], model.jnt_dofadr[j]] for j in joint_ids])


# =====================================
# 5. 初期姿勢 + ランダムな姿勢で慣性を調べる
# =====================================
# 慣性は姿勢によって変わる。
# 特にroll軸は、腕をまっすぐ伸ばした姿勢(q=0)では質量が回転軸の近くに
# 集まるため、慣性がほぼ0になってしまう。
# そこで「全姿勢のうち最大の慣性」を基準にゲインを決める。

J_q0 = joint_inertias(model.qpos0)

samples = [J_q0]
for _ in range(N_SAMPLES):
    qpos = model.qpos0.copy()
    for j in joint_ids:
        lo, hi = model.jnt_range[j]
        qpos[model.jnt_qposadr[j]] = rng.uniform(lo, hi)
    samples.append(joint_inertias(qpos))

samples = np.array(samples)
J_min = samples.min(axis=0)
J_max = samples.max(axis=0)


# =====================================
# 6. 各関節のPDゲインを計算(最大慣性を基準)
# =====================================

print("\n===== PDゲイン計算結果 =====")

print(f"Natural frequency = {fn:.2f} Hz")
print(f"Damping ratio = {zeta:.2f}")
print(f"Angular frequency = {wn:.3f} rad/s")
print(f"Sampled poses = {N_SAMPLES} (+ q0)")

for i, joint_name in enumerate(JOINT_NAMES):

    J = J_max[i]

    # PDゲイン
    kp = J * wn**2
    kv = 2.0 * zeta * J * wn

    print(f"\n{joint_name}")
    print(f"Inertia at q0 = {J_q0[i]:.6f} kg*m^2")
    print(f"Inertia min   = {J_min[i]:.6f} kg*m^2")
    print(f"Inertia max   = {J_max[i]:.6f} kg*m^2  <- ゲイン計算に使用")
    print(f"kp = {kp:.3f}")
    print(f"kv = {kv:.3f}")


print("\n===== Calculation Complete =====")