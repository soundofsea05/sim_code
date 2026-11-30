"""
SRL_v4.xml の剛体の指を、「骨 + ばね付きパッド(タクセル)」のゴム指に置き換えて SRL_v6.xml を作る。

考え方(接地面の再現):
  ・ゴム指の把持面を、小さな球(パッド)で覆う。
  ・各パッドは、指の表面に垂直な向きにだけ動けるばね付きのスライド関節で支える。
  ・物体に押されたパッドだけがへこむので、「物体に触れているパッドの集合 = 接地面」になる。
  ・パッドの可動範囲(range)の限界 = 内部の骨に当たる深さ(CADから 約15 mm)。

使い方:  python generate_taxel_finger.py
  → models/SRL_v4.xml を読み、models/SRL_v6.xml を書き出す
"""
import re
import sys
from pathlib import Path

import numpy as np

# =====================================
# 設定
# =====================================
# --- ゴムの硬さ ---------------------------------------------------
PAD_STIFFNESS = 300.0     # パッド1個のばね定数 [N/m] ← 大きいほど硬い(へこみにくい)
PAD_DAMPING   = 1.5       # パッドの減衰 [N*s/m]
PAD_ARMATURE  = 0.002     # パッドの見かけの慣性 [kg] (計算を安定させるための値)
FRICTION      = "1.2 0.005 0.0001"   # ゴムの摩擦係数(滑り, ねじり, 転がり)

# --- 質量 ---------------------------------------------------------
MASS_RUBBER = 0.05        # ゴム部(+粉)の質量 [kg] (パッドに等分する)
MASS_HOLDER = 0.03        # 剛体部(ホルダ・リンク・骨)の質量 [kg]

# --- パッドの配置(細かいほど接地面が滑らかだが重い) ----------------
N_RINGS   = 5             # 円筒部の軸方向の列の数
N_PHI     = 9             # 円周方向の数(把持面側 ±PHI_MAX の範囲)
PHI_MAX   = 90            # 把持面の中心から左右に何度までパッドを置くか [度]
TIP       = ((0, 1), (30, 5), (60, 7))   # 先端の半球部: (軸からの角度[度], その列のパッド数)
PAD_RADIUS = 0.005        # パッド球の半径 [m]

# --- CADから ----------------------------------------------------------
R_FINGER = 0.0215                                   # ゴム指の半径(Φ43)
R_BONE   = 0.0061                                   # 内部の骨(中心の棒)の半径
BASE = np.array([0.017143, 0.031351, 0.0])          # 根元の中心(指フレーム, 閉状態)
SPH  = np.array([0.054928, 0.023967, 0.0])          # 先端球の中心
STROKE = 0.014                                      # パッドが沈める深さ [m] (外面→骨 = 21.5-6.1 = 15.4 mm から余裕を引いた値)

L_CYL = float(np.linalg.norm(SPH - BASE))
D_AX = (SPH - BASE) / L_CYL                         # 指の軸方向
E_U = np.array([0.0, 0.0, 1.0])                     # 接線方向
E_IN = np.cross(D_AX, E_U)                          # 軸に垂直で、中心軸(把持物体)側を向く方向
if E_IN[1] > 0:
    E_IN = -E_IN


def make_pads():
    """[(中心, 沈む向き(内向き), 外面の点)]"""
    out = []
    phis = np.radians(np.linspace(-PHI_MAX, PHI_MAX, N_PHI))
    for s in np.linspace(0.005, L_CYL - 0.004, N_RINGS):
        for ph in phis:
            n = np.cos(ph) * E_IN + np.sin(ph) * E_U
            p = BASE + s * D_AX + R_FINGER * n
            out.append((p - PAD_RADIUS * n, -n))
    for a_deg, nphi in TIP:
        a = np.radians(a_deg)
        phs = np.radians(np.linspace(-PHI_MAX, PHI_MAX, nphi)) if nphi > 1 else [0.0]
        for ph in phs:
            n = np.cos(a) * D_AX + np.sin(a) * (np.cos(ph) * E_IN + np.sin(ph) * E_U)
            p = SPH + R_FINGER * n
            out.append((p - PAD_RADIUS * n, -n))
    return out


def f(x):
    return f"{x:.6f}"


def finger_block(i, quat, contype, conaffinity, pads):
    mass_pad = MASS_RUBBER / len(pads)
    lines = []
    lines.append(f'''<body name="finger{i}" pos="0.121 0 0" quat="{quat}">
                                            <joint name="joint_finger{i}"
                                                type="hinge"
                                                pos="-0.00799 0.02386 0"
                                                axis="0 0 1"
                                                range="-0.05 1.45"
                                                limited="true"/>

                                            <!-- 剛体部(ホルダ・リンク・骨)の質量 -->
                                            <inertial pos="0.017 0.031 0" mass="{MASS_HOLDER}" diaginertia="2e-5 2e-5 2e-5"/>

                                            <!-- 内部の骨(中心の棒, 半径6.1mm)。パッドが沈み切った後の最終的な壁 -->
                                            <geom name="finger{i}_bone" type="capsule"
                                                fromto="{f(BASE[0] + 0.004 * D_AX[0])} {f(BASE[1] + 0.004 * D_AX[1])} 0  {f(BASE[0] + 0.046 * D_AX[0])} {f(BASE[1] + 0.046 * D_AX[1])} 0"
                                                size="{R_BONE}" mass="0.001" contype="16" conaffinity="1"
                                                rgba="0.9 0.9 0.9 1"/>

                                            <!-- ゴムの元の外形(表示専用。接触なし・質量ほぼ0) -->
                                            <geom name="finger{i}_skin_cyl" type="cylinder"
                                                fromto="{f(BASE[0])} {f(BASE[1])} 0  {f(SPH[0])} {f(SPH[1])} 0"
                                                size="{R_FINGER}" mass="0.00001" contype="0" conaffinity="0"
                                                rgba="0.12 0.12 0.12 0.18"/>
                                            <geom name="finger{i}_skin_tip" type="sphere"
                                                pos="{f(SPH[0])} {f(SPH[1])} 0"
                                                size="{R_FINGER}" mass="0.00001" contype="0" conaffinity="0"
                                                rgba="0.12 0.12 0.12 0.18"/>
''')
    for k, (c, ax) in enumerate(pads):
        lines.append(f'''                                            <body name="finger{i}_pad{k}" pos="{f(c[0])} {f(c[1])} {f(c[2])}">
                                                <joint name="finger{i}_pad{k}_j" type="slide" axis="{f(ax[0])} {f(ax[1])} {f(ax[2])}"
                                                    range="0 {STROKE}" limited="true"
                                                    stiffness="{PAD_STIFFNESS}" damping="{PAD_DAMPING}" armature="{PAD_ARMATURE}"/>
                                                <geom name="finger{i}_pad{k}" type="sphere" size="{PAD_RADIUS}" mass="{mass_pad:.6f}"
                                                    contype="{contype}" conaffinity="{conaffinity}" friction="{FRICTION}"
                                                    rgba="0.12 0.12 0.12 1"/>
                                            </body>
''')
    lines.append('                                        </body>')
    return "".join(lines)


def main():
    project_dir = Path(__file__).resolve().parent.parent
    src_path = Path(sys.argv[1]) if len(sys.argv) > 1 else project_dir / "models" / "SRL_v4.xml"
    dst_path = Path(sys.argv[2]) if len(sys.argv) > 2 else project_dir / "models" / "SRL_v6.xml"

    pads = make_pads()
    s = src_path.read_text(encoding="utf-8")

    # 衝突ビット: 指ごとに別のビット(2,4,8)。同じ指のパッド同士は衝突しない。
    #   別の指のパッド同士・物体(ビット1)とは衝突する。骨(16)はパッドと衝突しない。
    bits = {1: 2, 2: 4, 3: 8}
    for i, quat in ((1, "1 0 0 0"), (2, "0.5 0.866025 0 0"), (3, "-0.5 0.866025 0 0")):
        aff = 1 + sum(b for j, b in bits.items() if j != i)
        pat = re.compile(r'<body name="finger%d".*?</body>' % i, re.S)
        if not pat.search(s):
            raise ValueError(f"finger{i} body not found in {src_path}")
        s = pat.sub(lambda m: finger_block(i, quat, bits[i], aff, pads), s, count=1)

    s = s.replace('<mujoco model="SRL_6DOF_jamming_v4">', '<mujoco model="SRL_6DOF_jamming_v6_taxel">')
    dst_path.write_text(s, encoding="utf-8")
    print("written:", dst_path)
    print(f"1本あたり パッド {len(pads)} 個 (自由度 {len(pads)}) → 3本で {3 * len(pads)} 自由度")
    area_grip = np.pi * R_FINGER * L_CYL + np.pi * R_FINGER ** 2      # 把持面(円筒の内側半分 + 先端半球の内側半分)
    print(f"パッド1個の担当面積 ≈ {area_grip / len(pads) * 1e6:.0f} mm^2 (概算)")


if __name__ == "__main__":
    main()