"""
SRL_v4.xml の剛体の指(円筒+球)を、弾性変形するゴム指(MuJoCoの flexcomp)に置き換えて
SRL_v5.xml を作るスクリプト。 numpy だけで動く。

使い方:
  python generate_soft_finger.py          → models/SRL_v4.xml を読み、models/SRL_v5.xml を書き出す
  python generate_soft_finger.py --light  → 軽量版(メッシュを粗くし、固定する層を増やす)を
                                            models/SRL_v5_light.xml に書き出す
  下の「設定」を変えて再実行すれば、柔らかさやメッシュの細かさを変えられる。
"""
import re
import sys
import itertools
from pathlib import Path

import numpy as np

# =====================================
# 設定
# =====================================
# --- 柔らかさ・質量 ---------------------------------------------
EDGE_SOLREF = "0.006 1"     # 辺の長さ拘束の「硬さ」。 [時定数[s] 減衰比]
                            #   時定数を小さくすると硬くなる(下限は 2×timestep = 0.004)
                            #   大きくすると柔らかくなる(例: 0.01 → 約3倍柔らかい)
EDGE_SOLIMP = "0.95 0.99 0.001 0.5 2"
MASS_RUBBER = 0.05          # ゴム部(+粉)の質量 [kg] ← 質量を増やすと硬くなる
MASS_HOLDER = 0.03          # 剛体部(ホルダ・リンク)の質量 [kg]
FRICTION    = "1.2 0.005 0.0001"   # ゴムの摩擦係数(滑り, ねじり, 転がり)
RADIUS      = 0.001         # 接触判定の厚み(マージン) [m]

# --- メッシュの細かさ(細かいほど滑らかだが重い) ------------------
N_CROSS     = 3             # 断面の格子数 (3 → 8角形+中心の9点, 5 → 25点)
N_CYL       = 4             # 円筒部の層の数
TIP_ANGLES  = (30, 60, 78)  # 先端の半球部の層の角度[度]
RHO_SCALE   = 1.03          # 断面頂点の半径 = 指の半径 × この値(多角形の面積不足を補う)
PIN_LAYERS  = 1             # 根元から何層を指ホルダに固定するか(増やすと軽くなる。実機ではホルダが根元を覆う)

# --- ソルバ設定(計算を軽くする) -----------------------------------
SOLVER_TOLERANCE  = "1e-6"  # 既定 1e-8。柔軟体のモデルでは 1e-6 で十分なことが多い
SOLVER_ITERATIONS = "50"    # 既定 100

# --- 指の寸法(CADから) -------------------------------------------
R_FINGER = 0.0215
BASE = np.array([0.017143, 0.031351, 0.0])   # 根元の中心(指フレーム, 閉状態)
SPH  = np.array([0.054928, 0.023967, 0.0])   # 先端球の中心
L_CYL = float(np.linalg.norm(SPH - BASE))


# =====================================
# 四面体メッシュ(円筒 + 先端半球)
# =====================================
def build_mesh():
    d = (SPH - BASE) / L_CYL
    e_u = np.array([0.0, 0.0, 1.0])
    e_v = np.cross(d, e_u)

    layers = [(L_CYL * k / (N_CYL - 1), R_FINGER * RHO_SCALE) for k in range(N_CYL)]
    for a in np.radians(TIP_ANGLES):
        layers.append((L_CYL + R_FINGER * np.sin(a), R_FINGER * np.cos(a) * RHO_SCALE))
    nl = len(layers)

    g = np.linspace(-1, 1, N_CROSS)
    pts = []
    for (s, r) in layers:
        for u in g:
            for v in g:
                x = u * np.sqrt(1 - v * v / 2)
                y = v * np.sqrt(1 - u * u / 2)
                pts.append(BASE + s * d + r * (x * e_u + y * e_v))
    pts = np.array(pts)

    def idx(l, i, j):
        return (l * N_CROSS + i) * N_CROSS + j

    tets = []
    for l in range(nl - 1):
        for i in range(N_CROSS - 1):
            for j in range(N_CROSS - 1):
                for perm in itertools.permutations(range(3)):
                    c = [0, 0, 0]
                    vs = [tuple(c)]
                    for ax in perm:
                        c[ax] = 1
                        vs.append(tuple(c))
                    ids = [idx(l + dl, i + di, j + dj) for (di, dj, dl) in vs]
                    p = pts[ids]
                    vol = np.linalg.det(np.array([p[1] - p[0], p[2] - p[0], p[3] - p[0]])) / 6
                    if vol < 0:
                        ids[1], ids[2] = ids[2], ids[1]
                    tets.append(ids)
    return pts, np.array(tets), N_CROSS * N_CROSS      # 根元の層の頂点数


# =====================================
# XML の書き換え
# =====================================
def finger_block(i, quat, point_str, elem_str, pin_str):
    return f'''<body name="finger{i}" pos="0.121 0 0" quat="{quat}">
                                            <joint name="joint_finger{i}"
                                                type="hinge"
                                                pos="-0.00799 0.02386 0"
                                                axis="0 0 1"
                                                range="-0.05 1.45"
                                                limited="true"/>

                                            <!-- 剛体部(ホルダ・リンク相当)の質量 -->
                                            <inertial pos="0.017 0.031 0" mass="{MASS_HOLDER}" diaginertia="2e-5 2e-5 2e-5"/>

                                            <!-- ゴム指(弾性変形する柔軟体)。根元の層は指ホルダに固定(pin) -->
                                            <flexcomp name="finger{i}_soft" type="direct" dim="3"
                                                radius="{RADIUS}" mass="{MASS_RUBBER}" rgba="0.12 0.12 0.12 1"
                                                point="{point_str}"
                                                element="{elem_str}">
                                                <edge equality="true" solref="{EDGE_SOLREF}" solimp="{EDGE_SOLIMP}"/>
                                                <contact selfcollide="none" friction="{FRICTION}"/>
                                                <pin id="{pin_str}"/>
                                            </flexcomp>
                                        </body>'''


def main():
    global N_CYL, TIP_ANGLES, PIN_LAYERS
    light = "--light" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if light:
        N_CYL, TIP_ANGLES, PIN_LAYERS = 3, (45, 75), 2

    project_dir = Path(__file__).resolve().parent.parent
    default_dst = "SRL_v5_light.xml" if light else "SRL_v5.xml"
    src_path = Path(args[0]) if len(args) > 0 else project_dir / "models" / "SRL_v4.xml"
    dst_path = Path(args[1]) if len(args) > 1 else project_dir / "models" / default_dst

    pts, tets, n_layer_pts = build_mesh()
    n_pin = n_layer_pts * PIN_LAYERS
    point_str = " ".join(f"{v:.6f}" for v in pts.reshape(-1))
    elem_str = " ".join(str(int(v)) for v in tets.reshape(-1))
    pin_str = " ".join(str(i) for i in range(n_pin))

    s = src_path.read_text(encoding="utf-8")
    for i, quat in ((1, "1 0 0 0"), (2, "0.5 0.866025 0 0"), (3, "-0.5 0.866025 0 0")):
        pat = re.compile(r'<body name="finger%d".*?</body>' % i, re.S)
        if not pat.search(s):
            raise ValueError(f"finger{i} body not found in {src_path}")
        s = pat.sub(lambda m: finger_block(i, quat, point_str, elem_str, pin_str), s, count=1)

    opt_old = '<option timestep="0.002" integrator="implicitfast"/>'
    if opt_old not in s:
        raise ValueError("<option> の行が見つかりません: " + opt_old)
    s = s.replace(opt_old, f'<option timestep="0.002" integrator="implicitfast" '
                           f'tolerance="{SOLVER_TOLERANCE}" iterations="{SOLVER_ITERATIONS}"/>')
    model_name = "SRL_6DOF_jamming_v5_light" if light else "SRL_6DOF_jamming_v5"
    s = s.replace('<mujoco model="SRL_6DOF_jamming_v4">', f'<mujoco model="{model_name}">')
    dst_path.write_text(s, encoding="utf-8")

    print("written:", dst_path)
    print(f"1本あたり 頂点 {len(pts)} / 四面体 {len(tets)} / 固定(pin)する頂点 {n_pin}"
          f"(自由な頂点 {len(pts) - n_pin} → 自由度 {3 * (len(pts) - n_pin)})")


if __name__ == "__main__":
    main()