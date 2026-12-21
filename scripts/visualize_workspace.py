"""
ハンド(gripper_tip)の位置と向きが取れる領域を可視化する(MuJoCo版)

考え方:
  1. 6つの腕の関節を、可動範囲(range)の中でランダムに動かす(モンテカルロ法)
  2. 順運動学で、手先の位置(gripper_tip)と、手先の軸の向き(サイトのx軸 = グリッパーの軸)を求める
  3. 腕が板や他のリンクにぶつかる姿勢は除く(CHECK_COLLISION)
  4. 得られた点の集まりを図にする
       ・手先位置の到達領域(3D、上面・側面・正面の密度)
       ・向きの自由度: 位置ごとに、手先の軸が向ける方向(26方向のうち何方向か)
       ・特定の位置で、手先の軸が向ける方向

使い方:  python visualize_workspace.py
  → workspace.png (図) と workspace.npz (点のデータ) を、プロジェクトのフォルダに書き出す
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent.parent

# =====================================
# 設定
# =====================================
MODEL_NAME = "SRL_v4.1.1.xml"     # 腕の運動学は v4〜v6 で同じ。干渉判定が速い v4 を推奨
N_SAMPLES = 100_000           # サンプル数(増やすほど滑らか。10万で約10秒〜1分)
CHECK_COLLISION = True        # True: 腕が板・他のリンクにぶつかる姿勢を除く
SEED = 0

ARM_JOINTS = [
    "joint_shoulder_roll", "joint_shoulder_yaw", "joint_elbow_pitch",
    "joint_hand_roll", "joint_hand_pitch", 
]   #joint_hand_yaw は v4.1.1 では使わないので除外
TIP_SITE = "gripper_tip"

# 向きの図の設定
VOXEL = 0.10                  # 器用さの図のマス目の大きさ [m]
SLAB_Y = 0.10                 # 器用さの図は |y| < この値 の範囲を重ねて描く [m]
MIN_SAMPLES_PER_VOXEL = 20    # これ未満のマス目は描かない(サンプルが少ないと器用さを低く見積もるため)
ORIENT_POINTS = [(0.5, 0.0, 0.85), (0.9, 0.0, 0.85), (0.7, 0.5, 0.85)]   # 向きを調べる位置 [m]
ORIENT_RADIUS = 0.10          # 上の位置から、この半径内のサンプルを使う [m]

OUT_PNG = PROJECT_DIR / "workspace.png"
OUT_NPZ = PROJECT_DIR / "workspace.npz"

# 日本語フォント(Windows: Meiryo / Yu Gothic / MS Gothic のどれかがあれば表示される)
plt.rcParams["font.sans-serif"] = ["Meiryo", "Yu Gothic", "MS Gothic", "Hiragino Sans", "IPAexGothic", "DejaVu Sans"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False


# =====================================
# 1. サンプリング(MuJoCo)
# =====================================
def sample_workspace(model_path, n_samples, check_collision, seed):
    """関節をランダムに動かして、手先の位置 T(N,3) と、手先の軸の向き A(N,3) を返す"""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)

    jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS]
    if min(jids) < 0:
        raise ValueError("ARM_JOINTS の名前がモデルにありません")
    qadr = [model.jnt_qposadr[j] for j in jids]
    lo = np.array([model.jnt_range[j][0] for j in jids])
    hi = np.array([model.jnt_range[j][1] for j in jids])
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TIP_SITE)

    # 指同士の接触は無視する(全閉の姿勢では指先が触れ合うため)
    finger_geoms = set()
    for g in range(model.ngeom):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if nm.startswith("finger"):
            finger_geoms.add(g)

    rng = np.random.default_rng(seed)
    T, A = [], []
    n_col = 0
    for i in range(n_samples):
        data.qpos[:] = model.qpos0
        data.qpos[qadr] = rng.uniform(lo, hi)

        if check_collision:
            mujoco.mj_fwdPosition(model, data)             # 位置の計算 + 干渉判定
            bad = False
            for k in range(data.ncon):
                c = data.contact[k]
                if c.geom[0] in finger_geoms and c.geom[1] in finger_geoms:
                    continue
                bad = True
                break
            if bad:
                n_col += 1
                continue
        else:
            mujoco.mj_kinematics(model, data)

        T.append(data.site_xpos[sid].copy())
        A.append(data.site_xmat[sid].reshape(3, 3)[:, 0].copy())     # サイトのx軸 = グリッパーの軸

    print(f"サンプル {n_samples} 個 → 干渉なし {len(T)} 個 ({len(T) / n_samples * 100:.1f}%)  干渉で除外 {n_col} 個")
    return np.array(T), np.array(A)


# =====================================
# 2. 図の作成
# =====================================
def make_figures(T, A, out_png, shoulder=(0.08, 0.0, 0.85)):
    rng = np.random.default_rng(0)

    # 手先の軸の向きを、26方向(立方体の面・辺・頂点の方向)のどれに近いかで分類
    dirs = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)], float)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    bin_ = np.argmax(A @ dirs.T, axis=1)

    r = np.linalg.norm(T - np.array(shoulder), axis=1)
    print("手先位置の範囲  x:[%.2f, %.2f]  y:[%.2f, %.2f]  z:[%.2f, %.2f]" % (
        T[:, 0].min(), T[:, 0].max(), T[:, 1].min(), T[:, 1].max(), T[:, 2].min(), T[:, 2].max()))
    print("肩からの距離  最大 %.3f m / 最小 %.3f m" % (r.max(), r.min()))

    fig = plt.figure(figsize=(17, 10))

    # (1) 3D
    sub = rng.choice(len(T), min(20000, len(T)), replace=False)
    ax = fig.add_subplot(2, 3, 1, projection="3d")
    ax.scatter(T[sub, 0], T[sub, 1], T[sub, 2], c=T[sub, 2], s=1, cmap="viridis")
    ax.plot([0], [0], [shoulder[2]], "r^", ms=8)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
    ax.set_title("手先位置の到達領域(3D)  赤▲=ロボットの根元")
    ax.set_box_aspect((1, 1, 1))

    # (2)-(4) 密度(上面・側面・正面)
    def density(ax, u, v, xl, yl, title):
        h = ax.hexbin(T[:, u], T[:, v], gridsize=80, cmap="magma", bins="log", mincnt=1)
        ax.set_aspect("equal"); ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(title)
        plt.colorbar(h, ax=ax, label="log10(サンプル数)")
    density(fig.add_subplot(2, 3, 2), 0, 1, "x [m]", "y [m]", "上面図(x-y)")
    density(fig.add_subplot(2, 3, 3), 0, 2, "x [m]", "z [m]", "側面図(x-z)  板は x=-0.08〜0")
    density(fig.add_subplot(2, 3, 4), 1, 2, "y [m]", "z [m]", "正面図(y-z)")

    # (5) 器用さ: マス目ごとに、手先の軸が26方向のうち何方向を取れるか
    slab = np.abs(T[:, 1]) < SLAB_Y
    ix = np.floor(T[slab, 0] / VOXEL).astype(int)
    iz = np.floor(T[slab, 2] / VOXEL).astype(int)
    cover, cnt = {}, {}
    for a, b, d in zip(ix, iz, bin_[slab]):
        cover.setdefault((a, b), set()).add(d)
        cnt[(a, b)] = cnt.get((a, b), 0) + 1
    Xc, Zc, Cc = [], [], []
    for (a, b), s in cover.items():
        if cnt[(a, b)] < MIN_SAMPLES_PER_VOXEL:
            continue
        Xc.append((a + 0.5) * VOXEL); Zc.append((b + 0.5) * VOXEL); Cc.append(len(s) / 26)
    ax = fig.add_subplot(2, 3, 5)
    sc = ax.scatter(Xc, Zc, c=Cc, s=170, marker="s", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("z [m]")
    ax.set_title(f"向きの自由度(x-z, |y|<{SLAB_Y} m)\n手先の軸が向ける方向の割合(26方向)")
    plt.colorbar(sc, ax=ax, label="取れる方向の割合")

    # (6) 特定の位置で、手先の軸が向ける方向
    ax = fig.add_subplot(2, 3, 6, projection="3d")
    u = np.linspace(0, 2 * np.pi, 30); v = np.linspace(0, np.pi, 15)
    ax.plot_wireframe(np.outer(np.cos(u), np.sin(v)), np.outer(np.sin(u), np.sin(v)),
                      np.outer(np.ones_like(u), np.cos(v)), color="lightgray", lw=0.3)
    for p, c in zip(ORIENT_POINTS, ["tab:red", "tab:blue", "tab:green"]):
        m = np.linalg.norm(T - np.array(p), axis=1) < ORIENT_RADIUS
        d = A[m]
        if len(d) > 0:
            s = rng.choice(len(d), min(len(d), 1500), replace=False)
            ax.scatter(d[s, 0], d[s, 1], d[s, 2], s=2, c=c,
                       label=f"{p}: {m.sum()}個, {len(set(bin_[m]))}/26方向")
        else:
            print(f"位置 {p} の近くにサンプルがありません(到達できないか、サンプル不足)")
    ax.set_box_aspect((1, 1, 1)); ax.legend(fontsize=7, loc="upper left")
    ax.set_title(f"その位置(半径{ORIENT_RADIUS * 100:.0f} cm)で手先の軸が向ける方向")

    plt.tight_layout()
    plt.savefig(out_png, dpi=110)
    print("図を保存しました:", out_png)


def main():
    model_path = PROJECT_DIR / "models" / MODEL_NAME
    T, A = sample_workspace(model_path, N_SAMPLES, CHECK_COLLISION, SEED)
    np.savez_compressed(OUT_NPZ, T=T, A=A)
    print("データを保存しました:", OUT_NPZ)
    make_figures(T, A, OUT_PNG)
    plt.show()


if __name__ == "__main__":
    main()