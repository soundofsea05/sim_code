"""
関節の軸の並び(配置順)の違う腕を、「やりたい作業」を基準に比べる

考え方:
  作業 = 「手先をこの位置に置き、手先の軸(グリッパーの軸)をこの向きにする」 を、
         位置の格子 × 向きの一覧 で多数つくる。
  各候補の腕について、すべての作業を逆運動学(IK)で解き、次を調べる。
    1. 届くか      : 位置と向きを満たす姿勢が、関節の可動範囲内・板に干渉せずに見つかる割合
    2. 動かしやすさ : その姿勢での、ヤコビアンの最小特異値(小さいほど特異姿勢に近く、動かしにくい)
    3. モーターの負荷: その姿勢で重力を支えるのに必要な関節トルク(手先に物体の質量も加える)

  MuJoCoは使わない(numpyだけ)。板との干渉は簡易な近似。腕の自己干渉は含まれないので、
  有力な候補を絞ったあとで、compare_workspace.py(MuJoCoの干渉判定つき)でも確認すること。

使い方:
  1) python generate_arm_variants.py --candidates   で候補のモデルを作る
  2) python compare_configs.py
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent.parent

# =====================================
# 設定
# =====================================
# 比べるモデル: (表示名, ファイル名)   ファイルが無ければスキップ
MODELS = [
    ("XZYXY", "SRL_c_XZYXY.xml"),
    ("XZYYZ", "SRL_c_XZYYZ.xml"),
    ("ZYYXY", "SRL_c_ZYYXY.xml"),
    ("ZYYYZ", "SRL_c_ZYYYZ.xml"),
    ("ZYYYX", "SRL_c_ZYYYX.xml"),
    ("6自由度(参考)", "SRL_v4_equal6.xml"),
]

# 作業の位置: 手先(gripper_tip)を置く位置の格子 [m]  (x:前方, y:左右, z:高さ。ロボットの根元の高さは z=0.85)
X_RANGE, Y_RANGE, Z_RANGE = (0.35, 0.75), (-0.3, 0.3), (0.55, 1.05)
GRID_STEP = 0.1

# 作業の向き: 手先の軸をこの向きにする(名前: 向きのベクトル)
DIRECTIONS = {
    "真下":        (0, 0, -1),
    "前方(水平)":  (1, 0, 0),
    "斜め前下":    (1, 0, -1),
    "左から":      (0, 1, 0),
    "右から":      (0, -1, 0),
    "左斜め下":    (0, 1, -1),
    "右斜め下":    (0, -1, -1),
}
TOL_POS = 0.003            # 位置の許容誤差 [m]
TOL_ANGLE_DEG = 10.0       # 向きの許容誤差 [度]。 軸がこの角度以内なら OK(3本指なら軸まわりの回転は問わない)
PAYLOAD_KG = 0.2           # 手先で持つ物体の質量 [kg](トルクの計算用)

# IK(逆運動学)の設定
RESTARTS = 12              # 作業ごとの、ランダムな初期姿勢の数
ITERS = 150
DAMPING = 0.05
STEP_LIMIT = 0.25          # 1反復での関節の最大変化 [rad]
ROT_SCALE = 0.2            # 向きの誤差[rad]を、位置の誤差[m]に換算する長さ [m]
SEED = 0
SINGULAR_TH = 0.03         # 最小特異値がこれ未満なら「特異姿勢に近い」とみなす(ROT_SCALE=0.2 のときの目安)

PLATE_C = np.array([-0.04, 0.0, 0.85])        # ベースの板(中心)
PLATE_HALF = np.array([0.04, 0.18, 0.25]) + 0.05   # 板の半寸法 + リンク半径の余裕
OUT_PNG = PROJECT_DIR / "compare_configs.png"

LANG = "ja"
TEXT = {
    "ja": dict(succ="届く割合(向き別)", sing="動かしやすさ\n(最小特異値 の中央値)", torq="関節トルクの上限\n(95パーセンタイル) [N*m]",
               overall="全作業での\n届く割合", title="関節の軸の並びによる比較", joint="関節"),
    "en": dict(succ="Success rate by approach direction", sing="Maneuverability\n(median of sigma_min)", torq="Joint torque, 95th pct [N*m]",
               overall="Overall success", title="Comparison of joint-axis arrangements", joint="joint"),
}
plt.rcParams["font.sans-serif"] = ["Meiryo", "Yu Gothic", "MS Gothic", "Hiragino Sans", "IPAexGothic", "DejaVu Sans"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False


# =====================================
# モデルの読み込み(直列の腕)
# =====================================
def _fl(s, d):
    return np.array([float(v) for v in s.split()]) if s else np.array(d, float)


def _quat2mat(q):
    w, x, y, z = np.array(q) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _lump(body, include_children):
    """ボディ内のジオムの質量と重心(ボディのフレームでの位置)。include_children=True なら子ボディ(指など)も含める"""
    items = []

    def walk(b, R, p, top):
        for g in b.findall("geom"):
            if g.get("mass") is None:
                continue
            m = float(g.get("mass"))
            if g.get("fromto"):
                f = _fl(g.get("fromto"), [0] * 6)
                c = (f[:3] + f[3:]) / 2
            else:
                c = _fl(g.get("pos"), [0, 0, 0])
            items.append((m, p + R @ c))
        if include_children or top is False:
            for ch in b.findall("body"):
                walk(ch, R @ _quat2mat(_fl(ch.get("quat"), [1, 0, 0, 0])), p + R @ _fl(ch.get("pos"), [0, 0, 0]), False)
    walk(body, np.eye(3), np.zeros(3), True)
    if not include_children:
        pass
    if not items:
        return 0.0, np.zeros(3)
    M = sum(m for m, _ in items)
    return M, sum(m * c for m, c in items) / M


class Arm:
    def __init__(self, path):
        root = ET.parse(path).getroot()
        base = root.find("worldbody").find("body")
        self.base_pos = _fl(base.get("pos"), [0, 0, 0])
        self.links = []
        b = base
        while True:
            c = b.find("body")
            if c is None:
                break
            b = c
            if b.get("name") == "hand":
                self.hand_pos = _fl(b.get("pos"), [0, 0, 0])
                self.hand_m, self.hand_com = _lump(b, include_children=True)
                self.site = _fl(b.find("site[@name='gripper_tip']").get("pos"), [0, 0, 0])
                break
            j = b.find("joint")
            m, com = _lump(b, include_children=False)
            self.links.append(dict(name=j.get("name"), pos=_fl(b.get("pos"), [0, 0, 0]),
                                   R0=_quat2mat(_fl(b.get("quat"), [1, 0, 0, 0])),
                                   axis=_fl(j.get("axis"), [0, 0, 1]) / np.linalg.norm(_fl(j.get("axis"), [0, 0, 1])),
                                   rng=_fl(j.get("range"), [-3.14, 3.14]), m=m, com=com))
        self.nj = len(self.links)
        self.lo = np.array([l["rng"][0] for l in self.links])
        self.hi = np.array([l["rng"][1] for l in self.links])

    def fk(self, q):
        """q:(N,nj) → 辞書(各関節の位置P, 世界座標の軸A, 各ボディの姿勢Rs/位置Ps, 手先位置tip, 手先の軸tool, ハンド位置/姿勢)"""
        N = len(q)
        R = np.tile(np.eye(3), (N, 1, 1))
        p = np.tile(self.base_pos, (N, 1))
        P, A, Rs, Ps = [], [], [], []
        for k, l in enumerate(self.links):
            p = p + np.einsum("nij,j->ni", R, l["pos"])
            R = R @ l["R0"]
            P.append(p.copy())
            A.append(np.einsum("nij,j->ni", R, l["axis"]))
            a = l["axis"]
            K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
            th = q[:, k][:, None, None]
            R = R @ (np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K))
            Rs.append(R.copy())
            Ps.append(p.copy())
        ph = p + np.einsum("nij,j->ni", R, self.hand_pos)
        tip = ph + np.einsum("nij,j->ni", R, self.site)
        return dict(P=np.stack(P, 1), A=np.stack(A, 1), Rs=Rs, Ps=Ps, tip=tip, tool=R[:, :, 0], Rh=R, ph=ph)

    def jacobian(self, f):
        P, A, tip = f["P"], f["A"], f["tip"]
        Jp = np.cross(A, tip[:, None, :] - P)             # (N,nj,3)
        return np.transpose(Jp, (0, 2, 1)), np.transpose(A, (0, 2, 1))     # (N,3,nj), (N,3,nj)

    def hits_plate(self, f):
        pts = np.concatenate([f["P"][:, 1:], f["ph"][:, None, :], f["tip"][:, None, :]], axis=1)
        seg = []
        for a in range(pts.shape[1] - 1):
            for t in np.linspace(0, 1, 5):
                seg.append(pts[:, a] * (1 - t) + pts[:, a + 1] * t)
        seg = np.stack(seg, 1)
        return np.all(np.abs(seg - PLATE_C) < PLATE_HALF, axis=2).any(1)

    def gravity_torque(self, f, payload):
        """各関節が、重力(+手先の物体)を支えるのに必要なトルク (N,nj) [N*m]"""
        g = np.array([0, 0, -9.81])
        N = len(f["tip"])
        masses, coms = [], []
        for k, l in enumerate(self.links):
            masses.append(np.full(N, l["m"]))
            coms.append(f["Ps"][k] + np.einsum("nij,j->ni", f["Rs"][k], l["com"]))
        masses.append(np.full(N, self.hand_m))
        coms.append(f["ph"] + np.einsum("nij,j->ni", f["Rh"], self.hand_com))
        masses.append(np.full(N, payload))
        coms.append(f["tip"])
        tau = np.zeros((N, self.nj))
        for i in range(self.nj):
            tot = np.zeros((N, 3))
            for k in range(i, len(masses)):                    # 関節 i より先にあるボディ
                tot += masses[k][:, None] * np.cross(coms[k] - f["P"][:, i], g)
            tau[:, i] = np.einsum("ni,ni->n", f["A"][:, i], tot)
        return tau


# =====================================
# 逆運動学(位置 + 手先の軸の向き)
# =====================================
def solve_ik(arm, pos, direc, rng):
    """作業(pos:(T,3), direc:(T,3))ごとに、ランダムな初期姿勢 RESTARTS 個から DLS 法で解く"""
    T = len(pos)
    N = T * RESTARTS
    tp = np.repeat(pos, RESTARTS, axis=0)
    td = np.repeat(direc, RESTARTS, axis=0)
    q = rng.uniform(arm.lo, arm.hi, (N, arm.nj))
    I6 = np.eye(6)
    for _ in range(ITERS):
        f = arm.fk(q)
        ep = tp - f["tip"]
        er = np.cross(f["tool"], td)
        Jp, Jr = arm.jacobian(f)
        J = np.concatenate([Jp, ROT_SCALE * Jr], axis=1)                       # (N,6,nj)
        e = np.concatenate([ep, ROT_SCALE * er], axis=1)                       # (N,6)
        A = J @ np.transpose(J, (0, 2, 1)) + DAMPING ** 2 * I6
        dq = np.einsum("nji,nj->ni", J, np.linalg.solve(A, e[:, :, None])[:, :, 0])
        dq = np.clip(dq, -STEP_LIMIT, STEP_LIMIT)
        q = np.clip(q + dq, arm.lo, arm.hi)
    f = arm.fk(q)
    ep = np.linalg.norm(tp - f["tip"], axis=1)
    ang = np.degrees(np.arccos(np.clip(np.einsum("ni,ni->n", f["tool"], td), -1, 1)))
    ok = (ep < TOL_POS) & (ang < TOL_ANGLE_DEG) & (~arm.hits_plate(f))
    return q, f, ok


def min_singular(arm, f):
    """手先の位置(3) + 軸の向き(2: 軸に垂直な成分) のヤコビアン(5行)の最小特異値"""
    Jp, Jr = arm.jacobian(f)
    t = f["tool"]
    h = np.where(np.abs(t[:, [2]]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
    u = np.cross(t, h)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(t, u)
    J5 = np.concatenate([Jp, ROT_SCALE * np.einsum("ni,nik->nk", u, Jr)[:, None, :],
                         ROT_SCALE * np.einsum("ni,nik->nk", v, Jr)[:, None, :]], axis=1)
    return np.linalg.svd(J5, compute_uv=False).min(axis=1)


# =====================================
# 評価
# =====================================
def make_tasks():
    xs = np.arange(X_RANGE[0], X_RANGE[1] + 1e-9, GRID_STEP)
    ys = np.arange(Y_RANGE[0], Y_RANGE[1] + 1e-9, GRID_STEP)
    zs = np.arange(Z_RANGE[0], Z_RANGE[1] + 1e-9, GRID_STEP)
    grid = np.array([(x, y, z) for x in xs for y in ys for z in zs])
    pos, dirs, names = [], [], []
    for name, d in DIRECTIONS.items():
        d = np.array(d, float) / np.linalg.norm(d)
        for p in grid:
            pos.append(p); dirs.append(d); names.append(name)
    return np.array(pos), np.array(dirs), np.array(names)


def evaluate(arm, pos, dirs, names, seed):
    rng = np.random.default_rng(seed)
    q, f, ok = solve_ik(arm, pos, dirs, rng)
    T = len(pos)
    ok = ok.reshape(T, RESTARTS)
    sig = min_singular(arm, f).reshape(T, RESTARTS)
    tau = arm.gravity_torque(f, PAYLOAD_KG).reshape(T, RESTARTS, arm.nj)
    sig_m = np.where(ok, sig, -1.0)
    best = sig_m.argmax(axis=1)                         # 作業ごとに、最も動かしやすい解を選ぶ
    solved = ok.any(axis=1)
    idx = np.arange(T)
    best_sig = sig[idx, best]
    best_tau = np.abs(tau[idx, best])
    res = dict(solved=solved, sig=best_sig, tau=best_tau, names=names, nj=arm.nj)
    return res


def summarize(label, r):
    s = r["solved"]
    per_dir = {n: s[r["names"] == n].mean() for n in DIRECTIONS}
    sg = r["sig"][s]
    tq = r["tau"][s]
    return dict(label=label, overall=s.mean(), per_dir=per_dir,
                sig_med=float(np.median(sg)) if len(sg) else 0.0,
                sig_p10=float(np.percentile(sg, 10)) if len(sg) else 0.0,
                near_sing=float((sg < SINGULAR_TH).mean()) if len(sg) else 1.0,
                tau95=np.percentile(tq, 95, axis=0) if len(sg) else np.zeros(r["nj"]),
                tau_max=tq.max(axis=0) if len(sg) else np.zeros(r["nj"]))


def print_table(rows):
    dn = list(DIRECTIONS)
    print("\n" + "=" * 130)
    print(f"{'モデル':14s}{'全作業':>8s}" + "".join(f"{n:>11s}" for n in dn) + f"{'σmin中央値':>12s}{'特異近い':>9s}{'トルク95%最大':>14s}")
    for r in rows:
        print(f"{r['label']:14s}{r['overall'] * 100:7.1f}%" + "".join(f"{r['per_dir'][n] * 100:10.1f}%" for n in dn)
              + f"{r['sig_med']:12.3f}{r['near_sing'] * 100:8.1f}%{r['tau95'].max():14.2f}")
    print("=" * 130)
    print(f"※ 数字は「作業(位置の格子 × 向き)のうち、解けた割合」。位置誤差 {TOL_POS * 1000:.0f} mm 以内・向きの誤差 {TOL_ANGLE_DEG:.0f}° 以内・関節の範囲内・板に干渉しない")
    print(f"※ σmin = 手先の位置・向きのヤコビアンの最小特異値(大きいほど動かしやすい)。 特異近い = σmin < {SINGULAR_TH} の割合(小さいほどよい)")
    print(f"※ トルク = 手先に {PAYLOAD_KG} kg を持ったときの、重力を支える関節トルクの95パーセンタイルのうち最大の関節の値(小さいほどよい)")
    print("※ 腕の自己干渉・指の干渉は含みません。有力な候補は compare_workspace.py(MuJoCoの干渉判定つき)でも確認してください")


def make_figure(rows, out):
    tx = TEXT[LANG]
    n = len(rows)
    fig, axs = plt.subplots(2, 2, figsize=(15, 10))
    cols = plt.cm.tab10(np.arange(n))
    dn = list(DIRECTIONS)
    ax = axs[0, 0]
    w = 0.8 / n
    for i, r in enumerate(rows):
        ax.bar(np.arange(len(dn)) + i * w, [r["per_dir"][d] * 100 for d in dn], w, label=r["label"], color=cols[i])
    ax.set_xticks(np.arange(len(dn)) + 0.4 - w / 2); ax.set_xticklabels(dn, rotation=20); ax.set_ylabel("%"); ax.set_ylim(0, 105)
    ax.set_title(tx["succ"]); ax.legend(fontsize=8, ncol=2)
    ax = axs[0, 1]
    ax.bar([r["label"] for r in rows], [r["overall"] * 100 for r in rows], color=cols)
    ax.set_ylim(0, 105); ax.set_ylabel("%"); ax.set_title(tx["overall"]); ax.tick_params(axis="x", rotation=20)
    ax = axs[1, 0]
    ax.bar([r["label"] for r in rows], [r["sig_med"] for r in rows], color=cols)
    ax.set_title(tx["sing"]); ax.tick_params(axis="x", rotation=20)
    ax = axs[1, 1]
    nj = max(len(r["tau95"]) for r in rows)
    w = 0.8 / n
    for i, r in enumerate(rows):
        t = np.zeros(nj); t[:len(r["tau95"])] = r["tau95"]
        ax.bar(np.arange(nj) + i * w, t, w, label=r["label"], color=cols[i])
    ax.set_xticks(np.arange(nj) + 0.4 - w / 2); ax.set_xticklabels([f"{tx['joint']}{k + 1}" for k in range(nj)])
    ax.set_title(tx["torq"])
    fig.suptitle(tx["title"], fontsize=14)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    plt.savefig(out, dpi=100)
    print("図を保存しました:", out)


def main():
    pos, dirs, names = make_tasks()
    print(f"作業の数 = 位置 {len(pos) // len(DIRECTIONS)} 点 × 向き {len(DIRECTIONS)} 通り = {len(pos)}")
    rows = []
    for label, fname in MODELS:
        path = PROJECT_DIR / "models" / fname
        if not path.exists():
            print(f"[{fname}] が見つからないのでスキップします")
            continue
        arm = Arm(path)
        print(f"[{label}] {arm.nj}自由度: {[l['name'] for l in arm.links]}")
        rows.append(summarize(label, evaluate(arm, pos, dirs, names, SEED)))
    print_table(rows)
    make_figure(rows, OUT_PNG)
    plt.show()


if __name__ == "__main__":
    main()