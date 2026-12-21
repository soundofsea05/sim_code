"""
関節数(自由度)の違う腕で、ハンドが取れる領域を比較する(MuJoCo版)

比べるもの:
  ・位置の到達領域(側面図の密度)と、到達体積
  ・向きの自由度: マス目ごとに、手先の軸が向ける方向(26方向のうち何方向か)
  ・特定の位置で、手先の軸が向ける方向(球面)

使い方:  python compare_workspace.py
  → compare_workspace.png (図) をプロジェクトのフォルダに書き出し、結果の表を表示する
  ※ 6自由度の v4 は関節の間隔が等間隔でないので、2列目に「等間隔の6自由度」(SRL_v4_equal6.xml)を並べる。
     自由度の違いだけを見るときは、2列目〜4列目(等間隔の6、5、4自由度)を比べる。
     SRL_v4_equal6.xml は generate_arm_variants.py --with-6dof で作る(無ければスキップされる)
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

PROJECT_DIR = Path(__file__).resolve().parent.parent

# =====================================
# 設定
# =====================================
MODELS = [
    ("6自由度 (v4)", "SRL_v4.xml"),
    ("6自由度 等間隔", "SRL_v4_equal6.xml"),     # 無ければスキップ。 generate_arm_variants.py --with-6dof で作る
    ("5自由度 (v4.1.1)", "SRL_v4.1.1.xml"),
    ("4自由度 (v4.2)", "SRL_v4.2.xml"),
]
TARGET_VALID = 300_000     # モデルごとに集める「干渉のない姿勢」の数(これに達するまでサンプリングを続ける)
                           #   → 干渉で除かれる割合がモデルごとに違っても、評価に使うサンプル数がそろう
MAX_RAW = 2_000_000        # サンプリング回数の上限(干渉が多すぎて目標に届かないときの打ち切り)
CHECK_COLLISION = True
SEED = 0

VOXEL = 0.15               # 向きの自由度を調べるマス目の大きさ [m]
K_PER_VOXEL = 60           # マス目ごとに、この数のサンプルを抜き出して数える(モデル間で公平にするため)。
                           #   これ未満しかサンプルがないマス目は、比較から除く
DEXTEROUS_TH = 0.8         # 取れる方向の割合がこれ以上のマス目を「器用な領域」とする
                           #   (理想的にランダムなら K=60 で約0.90になるので、1.0には届かない)
VOXEL_POS = 0.05           # 到達体積を数えるマス目の大きさ [m]
MIN_POS_SAMPLES = 3        # 到達体積: マス目にこれ以上サンプルがあれば「届く」とする
SLAB_Y = 0.15              # 向きの図(側面)は |y| < この値 のマス目を重ねる [m]
ORIENT_POINT = (0.7, 0.3, 0.85)   # 手先の軸が向ける方向を調べる位置 [m]
ORIENT_RADIUS = 0.10
SHOULDER = (0.08, 0.0, 0.85)      # 最大到達距離の基準(最初の関節)
OUT_PNG = PROJECT_DIR / "compare_workspace.png"

LANG = "ja"
TEXT = {
    "ja": dict(side="側面図(x-z): 手先の到達しやすさ", cov="向きの自由度 (x-z)\n手先の軸が向ける方向の割合", cbar_d="サンプル密度 (10万個あたり)",
               cbar_c="取れる方向の割合", sphere="手先の軸が向ける方向\n位置 {p} ±{r:.0f}cm", sph_label="{n}個, {k}/26方向",
               title="自由度による、ハンドの到達領域と向きの自由度の違い"),
    "en": dict(side="Side view (x-z): reachability density", cov="Orientation coverage (x-z)\nfraction of 26 tool-axis directions", cbar_d="sample density (per 100k)",
               cbar_c="fraction of directions", sphere="Tool-axis directions\nat {p} +-{r:.0f}cm", sph_label="{n} samples, {k}/26 dirs",
               title="Reachable workspace and orientation freedom vs. degrees of freedom"),
}

plt.rcParams["font.sans-serif"] = ["Meiryo", "Yu Gothic", "MS Gothic", "Hiragino Sans", "IPAexGothic", "DejaVu Sans"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False

DIRS26 = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)], float)
DIRS26 /= np.linalg.norm(DIRS26, axis=1, keepdims=True)



# =====================================
# サンプリング(MuJoCo)  ※ visualize_workspace.py の版に依存しないよう、このファイル内に持つ
# =====================================
def sample_workspace(model_path, target_valid, max_raw, check_collision, seed):
    """関節をランダムに動かして、手先の位置 T(N,3) と、手先の軸の向き A(N,3) を返す。
    干渉のない姿勢が target_valid 個たまるまで続ける(上限 max_raw 回)。"""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)

    # 腕の関節は、モデルから自動で拾う(joint_ で始まり、finger を含まない回転関節)
    jids = []
    for j in range(model.njnt):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if (model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and nm.startswith("joint_") and "finger" not in nm):
            jids.append(j)
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in jids]
    print(f"\n[{Path(model_path).name}] 腕の関節 ({len(jids)}自由度): {names}")
    if not jids:
        raise ValueError("腕の関節が見つかりません(joint_ で始まる回転関節がありません)")

    qadr = [model.jnt_qposadr[j] for j in jids]
    lo = np.array([model.jnt_range[j][0] for j in jids])
    hi = np.array([model.jnt_range[j][1] for j in jids])
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripper_tip")
    if sid < 0:
        raise ValueError("サイト gripper_tip が見つかりません")

    # 指同士の接触は無視する(全閉の姿勢では指先が触れ合うため)
    finger_geoms = set()
    for g in range(model.ngeom):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if nm.startswith("finger"):
            finger_geoms.add(g)

    rng = np.random.default_rng(seed)
    T, A = [], []
    raw = 0
    while len(T) < target_valid and raw < max_raw:
        raw += 1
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
                continue
        else:
            mujoco.mj_kinematics(model, data)

        T.append(data.site_xpos[sid].copy())
        A.append(data.site_xmat[sid].reshape(3, 3)[:, 0].copy())     # サイトのx軸 = グリッパーの軸

        if raw % 100_000 == 0:
            print(f"   ... {raw} 回試行 / 干渉なし {len(T)} 個 ({len(T) / raw * 100:.1f}%)")

    print(f"   試行 {raw} 回 → 干渉なし {len(T)} 個 ({len(T) / max(raw, 1) * 100:.1f}%)")
    if len(T) < target_valid:
        print(f"   ※ 目標の {target_valid} 個に届きませんでした(試行回数の上限 MAX_RAW に達した)")
    if len(T) == 0:
        raise RuntimeError("干渉のない姿勢が1つも見つかりません。CHECK_COLLISION=False を試してください")
    return np.array(T), np.array(A)


# =====================================
# 解析
# =====================================
def direction_bins(A):
    return np.argmax(A @ DIRS26.T, axis=1)


def voxel_coverage(T, bins, voxel, k, rng):
    """マス目ごとに k 個のサンプルを抜き出し、取れる方向の割合を返す。 {(ix,iy,iz): 割合}"""
    idx = np.floor(T / voxel).astype(np.int64)
    key = ((idx[:, 0] + 1000) * 10_000 + (idx[:, 1] + 1000)) * 10_000 + (idx[:, 2] + 1000)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    uniq, start, counts = np.unique(ks, return_index=True, return_counts=True)
    out = {}
    for u, s, c in zip(uniq, start, counts):
        if c < k:
            continue
        sel = order[s + rng.choice(c, k, replace=False)]
        out[tuple(idx[sel[0]])] = len(set(bins[sel])) / 26.0
    return out


def analyze(T, A):
    rng = np.random.default_rng(0)
    bins = direction_bins(A)
    r = np.linalg.norm(T - np.array(SHOULDER), axis=1)

    # 到達体積
    idx = np.floor(T / VOXEL_POS).astype(np.int64)
    _, cnt = np.unique(idx, axis=0, return_counts=True)
    reach_vol = (cnt >= MIN_POS_SAMPLES).sum() * VOXEL_POS ** 3

    # 向きの自由度
    cov = voxel_coverage(T, bins, VOXEL, K_PER_VOXEL, rng)
    vals = np.array(list(cov.values())) if cov else np.array([0.0])
    return dict(n=len(T), reach_max=r.max(), reach_vol=reach_vol, cov=cov, bins=bins,
                mean_cov=vals.mean(), dex_vol=(vals >= DEXTEROUS_TH).sum() * VOXEL ** 3, n_vox=len(cov))


def print_table(results):
    print("\n" + "=" * 96)
    print(f"{'モデル':16s}{'有効サンプル':>12s}{'最大到達[m]':>12s}{'到達体積[m3]':>14s}{'評価マス目':>10s}{'向き自由度(平均)':>16s}{'器用な領域[m3]':>16s}")
    for label, a, _, _ in results:
        print(f"{label:16s}{a['n']:12d}{a['reach_max']:12.3f}{a['reach_vol']:14.2f}{a['n_vox']:10d}{a['mean_cov']:16.3f}{a['dex_vol']:16.2f}")
    print("=" * 96)
    print(f"※ 向きの自由度 = マス目({VOXEL * 100:.0f} cm)ごとに {K_PER_VOXEL} 個のサンプルを抜き出したときの、26方向のうち取れる方向の割合の平均")
    print(f"※ 器用な領域 = 取れる方向の割合が {DEXTEROUS_TH} 以上のマス目の体積。 理想的にランダムな向きなら、割合は約 {1 - (25 / 26) ** K_PER_VOXEL:.2f}")
    print("※ 向きは「手先の軸の方向」だけを見ています。軸まわりの回転は含みません(3本指の対称なグリッパーでは影響が小さい)。")
    print("※ ランダムなサンプリングなので、「取れる」ことと「サンプルに出やすい」ことが混ざります。自由度が少ないほど、実際より低く出ます。")


# =====================================
# 図
# =====================================
def make_comparison(results, out_png):
    tx = TEXT[LANG]
    ncol = len(results)
    fig = plt.figure(figsize=(5.6 * ncol, 15))
    xe = np.linspace(-0.7, 1.4, 71)
    ze = np.linspace(-0.4, 2.1, 84)
    dens = []
    for _, a, T, _ in results:
        H, _, _ = np.histogram2d(T[:, 0], T[:, 2], bins=[xe, ze])
        dens.append(H / len(T) * 1e5)
    vmax = max(d.max() for d in dens)
    rng = np.random.default_rng(0)

    for c, (label, a, T, A) in enumerate(results):
        # 1行目: 側面図の密度(全モデル共通の色)
        ax = fig.add_subplot(3, ncol, c + 1)
        Hm = np.ma.masked_less(dens[c], 0.5)
        m = ax.pcolormesh(xe, ze, Hm.T, cmap="magma", norm=LogNorm(vmin=0.5, vmax=vmax))
        ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("z [m]")
        ax.set_title(f"{label}\n{tx['side']}")
        if c == ncol - 1:
            plt.colorbar(m, ax=ax, label=tx["cbar_d"])

        # 2行目: 向きの自由度(x-z スライス)
        ax = fig.add_subplot(3, ncol, ncol + c + 1)
        grid = {}
        for (ix, iy, iz), v in a["cov"].items():
            if abs((iy + 0.5) * VOXEL) < SLAB_Y:
                grid.setdefault((ix, iz), []).append(v)
        Xc = [(ix + 0.5) * VOXEL for (ix, iz) in grid]
        Zc = [(iz + 0.5) * VOXEL for (ix, iz) in grid]
        Cc = [np.mean(v) for v in grid.values()]
        sc = ax.scatter(Xc, Zc, c=Cc, s=260, marker="s", cmap="RdYlGn", vmin=0, vmax=1)
        ax.set_xlim(-0.7, 1.4); ax.set_ylim(-0.4, 2.1); ax.set_aspect("equal")
        ax.set_xlabel("x [m]"); ax.set_ylabel("z [m]"); ax.set_title(tx["cov"])
        if c == ncol - 1:
            plt.colorbar(sc, ax=ax, label=tx["cbar_c"])

        # 3行目: 特定の位置で、手先の軸が向ける方向
        ax = fig.add_subplot(3, ncol, 2 * ncol + c + 1, projection="3d")
        u = np.linspace(0, 2 * np.pi, 30); v = np.linspace(0, np.pi, 15)
        ax.plot_wireframe(np.outer(np.cos(u), np.sin(v)), np.outer(np.sin(u), np.sin(v)),
                          np.outer(np.ones_like(u), np.cos(v)), color="lightgray", lw=0.3)
        mask = np.linalg.norm(T - np.array(ORIENT_POINT), axis=1) < ORIENT_RADIUS
        d = A[mask]
        if len(d) > 0:
            s = rng.choice(len(d), min(len(d), 2000), replace=False)
            ax.scatter(d[s, 0], d[s, 1], d[s, 2], s=3, c="tab:blue",
                       label=tx["sph_label"].format(n=mask.sum(), k=len(set(a["bins"][mask]))))
            ax.legend(fontsize=8, loc="upper left")
        ax.set_box_aspect((1, 1, 1))
        ax.set_title(tx["sphere"].format(p=ORIENT_POINT, r=ORIENT_RADIUS * 100))

    fig.suptitle(tx["title"], fontsize=15)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    plt.savefig(out_png, dpi=100)
    print("図を保存しました:", out_png)


def main():
    results = []
    for i, (label, name) in enumerate(MODELS):
        path = PROJECT_DIR / "models" / name
        if not path.exists():
            if i == 0:
                raise FileNotFoundError(f"{path} がありません。models フォルダに置いてください")
            print(f"\n[{name}] が見つからないのでスキップします")
            continue
        T, A = sample_workspace(path, TARGET_VALID, MAX_RAW, CHECK_COLLISION, SEED)
        results.append((label, analyze(T, A), T, A))
    print_table(results)
    for label, a, _, _ in results:
        if a["n_vox"] < 100:
            print(f"※ {label}: 評価できたマス目が {a['n_vox']} 個と少ないです。TARGET_VALID を増やすか、K_PER_VOXEL を減らしてください")
    make_comparison(results, OUT_PNG)
    plt.show()


if __name__ == "__main__":
    main()