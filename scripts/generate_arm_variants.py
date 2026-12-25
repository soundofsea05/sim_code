"""
SRL_v4.xml を元に、関節数を減らした腕のモデルを作る。

  SRL_v4.1.xml : 5自由度  (hand_yaw を削除)
  SRL_v4.2.xml : 4自由度  (hand_yaw, hand_roll を削除)
  (--with-6dof を付けると) SRL_v4_equal6.xml : 6自由度を等間隔にしたもの(同じ条件で比べる用)

【SRL_v4.xml を編集していても、そのまま使えます】
  次のものを、お使いの SRL_v4.xml から自動で読み取ります。
    ・最初の関節・最後の関節の位置、最後の関節からハンドまでの距離 → アーム全体の長さ
    ・各モーターの大きさ・質量・色、リンクの太さ・質量(1mあたり)
    ・ベース(板)、ハンド(グリッパー)
  アーム全体の長さは v4 と同じにして、残した関節を、最初と最後の関節の間に等間隔で並べます。
  ゲイン(kp, kv)も、新しい形状から自動で計算します(calculate_gains.py と同じ方法)。

使い方:
  python generate_arm_variants.py             → models/ に SRL_v4.1.xml, SRL_v4.2.xml を書き出す
  python generate_arm_variants.py --with-6dof → SRL_v4_equal6.xml も書き出す
別の組み合わせを作りたいときは、下の VARIANTS に、残す関節を書く。

【関節の軸の並び順を比べたいとき】
  python generate_arm_variants.py --candidates
    → 5自由度で、関節の軸の並び(下の CANDIDATES)の違う候補を、models/SRL_c_<並び>.xml に書き出す。
      並びは X=ロール(腕の軸まわり) Y=ピッチ Z=ヨー を、根元から先端の順に書いた文字列。
      (例: XZYXY = 肩ロール・肩ヨー・肘ピッチ・手首ロール・手首ピッチ)
      腕の長さ・関節の等間隔・ハンド・ゲインの計算は、他のモデルと同じ。
"""
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

# =====================================
# 設定
# =====================================
# 作るモデル: ファイル名 -> 残す関節(腕の根元から先端の順。名前は joint_ を除いたもの)
VARIANTS = {
    "SRL_v4.1.xml": ["shoulder_roll", "shoulder_yaw", "elbow_pitch", "hand_roll", "hand_pitch"],
    "SRL_v4.2.xml": ["shoulder_roll", "shoulder_yaw", "elbow_pitch", "hand_pitch"],
}
OPTIONAL = {
    "SRL_v4_equal6.xml": ["shoulder_roll", "shoulder_yaw", "elbow_pitch", "hand_roll", "hand_pitch", "hand_yaw"],
}
# 5自由度の軸の並びの候補(根元 → 先端。 X=ロール Y=ピッチ Z=ヨー)
# python generate_arm_variants.py --candidates で、SRL_c_<並び>.xml として書き出す
CANDIDATES = {
    "XZYXY": "肩ロール-肩ヨー-肘ピッチ-手首ロール-手首ピッチ (v4.1。人の肩に近い構成)",
    "XZYYZ": "肩ロール-肩ヨー-肘ピッチ-手首ピッチ-手首ヨー (手首を パン・チルト型にした v4.1)",
    "ZYYXY": "ベース旋回-肩ピッチ-肘ピッチ-手首ロール-手首ピッチ (標準的な多関節アーム+手首ロール・ピッチ)",
    "ZYYYZ": "ベース旋回-肩ピッチ-肘ピッチ-手首ピッチ-手首ヨー (標準的な多関節アーム+手首パン・チルト)",
    "ZYYYX": "ベース旋回-肩ピッチ-肘ピッチ-手首ピッチ-手首ロール (古典的な5軸アーム。手先の向きは垂直面内のみ)",
}
AXIS_VEC = {"X": "1 0 0", "Y": "0 1 0", "Z": "0 0 1"}
AXIS_QUAT = {"X": "0.7071 0 0.7071 0", "Y": "0.7071 0.7071 0 0", "Z": None}     # モーターの円柱の軸を、関節軸に合わせる向き
GAIN_FN = 2.0          # ゲインの計算に使う固有振動数 [Hz]
GAIN_SAMPLES = 3000    # ゲインの計算で、最大慣性を探すための姿勢の数

LABELS = {"shoulder_roll": "Shoulder Roll", "shoulder_yaw": "Shoulder Yaw", "elbow_pitch": "Elbow Pitch",
          "hand_roll": "Hand Roll", "hand_pitch": "Hand Pitch", "hand_yaw": "Hand Yaw"}
LINK_RGBA = ["0.8 0.65 0.3 1", "0.3 0.7 0.6 1", "0.6 0.6 0.65 1", "0.7 0.5 0.7 1", "0.5 0.7 0.9 1"]


# =====================================
# 慣性とゲインの計算(calculate_gains.py と同じ方法。numpyのみ)
# =====================================
def _fl(s, d=None):
    return np.array([float(v) for v in s.split()]) if s else (np.array(d, float) if d is not None else None)


def _quat2mat(q):
    w, x, y, z = np.array(q) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _rot(axis, q):
    a = np.array(axis, float)
    a /= np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K


def _rot_to_z(v):
    v = v / np.linalg.norm(v)
    z = np.array([0, 0, 1.0])
    c = np.cross(z, v)
    if np.linalg.norm(c) < 1e-12:
        return np.eye(3) if v[2] > 0 else np.diag([1, -1, -1.0])
    K = np.array([[0, -c[2], c[1]], [c[2], 0, -c[0]], [-c[1], c[0], 0]])
    return np.eye(3) + K + K @ K * (1 - v[2]) / (c @ c)


def _geom_local(g):
    t = g.get("type", "sphere")
    m = float(g.get("mass"))
    s = _fl(g.get("size"), [0.0])
    if g.get("fromto"):
        f = _fl(g.get("fromto"))
        a, b = f[:3], f[3:]
        ctr, R, h, r = (a + b) / 2, _rot_to_z(b - a), np.linalg.norm(b - a) / 2, s[0]
    else:
        ctr, R, r, h = _fl(g.get("pos"), [0, 0, 0]), _quat2mat(_fl(g.get("quat"), [1, 0, 0, 0])), s[0], (s[1] if len(s) > 1 else 0)
    if t == "cylinder":
        I = np.diag([m * (3 * r * r + 4 * h * h) / 12] * 2 + [0.5 * m * r * r])
    elif t == "sphere":
        I = np.eye(3) * 0.4 * m * r * r
    elif t == "box":
        a_, b_, c_ = s
        I = np.diag([m / 3 * (b_ ** 2 + c_ ** 2), m / 3 * (a_ ** 2 + c_ ** 2), m / 3 * (a_ ** 2 + b_ ** 2)])
    else:
        raise ValueError("未対応のジオム: " + t)
    return m, ctr, R, I


class _Tree:
    def __init__(self, xml_text):
        self.root = ET.fromstring(xml_text).find("worldbody")
        self.joints, self.range = [], {}

        def scan(b):
            for j in b.findall("joint"):
                self.joints.append(j.get("name"))
                self.range[j.get("name")] = _fl(j.get("range"), [-3.14, 3.14])
            for c in b.findall("body"):
                scan(c)
        for b in self.root.findall("body"):
            scan(b)
        self.idx = {n: i for i, n in enumerate(self.joints)}

    def M(self, q):
        geoms, jaxes, jpos = [], {}, {}

        def walk(b, R, p, anc):
            p = p + R @ _fl(b.get("pos"), [0, 0, 0])
            R = R @ _quat2mat(_fl(b.get("quat"), [1, 0, 0, 0]))
            anc = list(anc)
            for j in b.findall("joint"):
                n = j.get("name")
                ax = R @ _fl(j.get("axis"), [0, 0, 1])
                ax /= np.linalg.norm(ax)
                jp = _fl(j.get("pos"), [0, 0, 0])
                pj = p + R @ jp
                jaxes[n], jpos[n] = ax, pj
                anc.append(n)
                R = R @ _rot(_fl(j.get("axis"), [0, 0, 1]), q.get(n, 0.0))
                p = pj - R @ jp
            for g in b.findall("geom"):
                if g.get("mass") is None:
                    continue
                m, c, Rg, I = _geom_local(g)
                Rw = R @ Rg
                geoms.append((m, p + R @ c, Rw @ I @ Rw.T, anc))
            for c in b.findall("body"):
                walk(c, R, p, anc)
        for b in self.root.findall("body"):
            walk(b, np.eye(3), np.zeros(3), [])
        n = len(self.joints)
        M = np.zeros((n, n))
        for m, com, I, anc in geoms:
            Jv, Jw = np.zeros((3, n)), np.zeros((3, n))
            for name in anc:
                i = self.idx[name]
                Jv[:, i] = np.cross(jaxes[name], com - jpos[name])
                Jw[:, i] = jaxes[name]
            M += m * Jv.T @ Jv + Jw.T @ I @ Jw
        return M


def compute_gains(xml_text, fn=GAIN_FN, zeta=1.0, n_samples=GAIN_SAMPLES, seed=0):
    """腕の関節ごとの (kp, kv)。全姿勢での最大慣性を基準にする(指3本は同じ角度で振る)"""
    T = _Tree(xml_text)
    arm = [j for j in T.joints if j.startswith("joint_") and "finger" not in j]
    fing = [j for j in T.joints if j.startswith("joint_finger")]
    flo, fhi = (T.range[fing[0]] if fing else (0.0, 0.0))
    ids = [T.idx[a] for a in arm]
    rng = np.random.default_rng(seed)
    wn = 2 * np.pi * fn
    S = [np.diag(T.M({}))[ids]]
    for qf in (flo, fhi):
        S.append(np.diag(T.M({f: qf for f in fing}))[ids])
    for _ in range(n_samples):
        q = {a: rng.uniform(*T.range[a]) for a in arm}
        qf = rng.uniform(flo, fhi)
        for f in fing:
            q[f] = qf
        S.append(np.diag(T.M(q))[ids])
    Jmax = np.array(S).max(0)
    return {a.replace("joint_", ""): (J * wn ** 2, 2 * zeta * J * wn) for a, J in zip(arm, Jmax)}


# =====================================
# 元の SRL_v4.xml から、寸法・仕様を読み取る
# =====================================
def parse_source(text):
    root = ET.fromstring(text)
    base = root.find("worldbody").find("body")
    info = dict(base_pos=base.get("pos", "0 0 0"), base_geoms=[dict(g.attrib) for g in base.findall("geom")],
                joints={}, order=[], x={})
    x = 0.0
    link_masses, link_radii = [], []
    b = base
    while True:
        child = b.find("body")
        if child is None:
            break
        b = child
        px = float(b.get("pos", "0 0 0").split()[0])      # 腕は x 方向にまっすぐ伸びている前提
        x += px
        if b.get("name") == "hand":
            info["hand_offset"] = px
            break
        j = b.find("joint")
        key = j.get("name").replace("joint_", "")
        n = int(re.sub(r"\D", "", b.get("name")))
        motor = next(dict(g.attrib) for g in b.findall("geom") if g.get("name") == f"motor{n}_body")
        for g in b.findall("geom"):
            if (g.get("name") or "").startswith("link"):
                s = [float(v) for v in g.get("size").split()]
                link_radii.append(s[0])
                link_masses.append(float(g.get("mass")) / (2 * s[1]))
        info["joints"][key] = dict(n=n, axis=j.get("axis"), range=j.get("range", "-3.14 3.14"), motor=motor)
        info["order"].append(key)
        info["x"][key] = x
    info["first_x"] = info["x"][info["order"][0]]
    info["last_x"] = info["x"][info["order"][-1]]
    info["link_radius"] = float(np.mean(link_radii)) if link_radii else 0.02
    info["link_mass_per_m"] = float(np.mean(link_masses)) if link_masses else 0.07 / 0.3
    return info


def attrs(d):
    return " ".join(f'{k}="{v}"' for k, v in d.items())


# =====================================
# XML の組み立て
# =====================================
def extract_block(text, name):
    m = re.search(r'<body name="%s"' % name, text)
    if not m:
        raise ValueError(f"body {name} が見つかりません")
    start, depth = m.start(), 0
    for t in re.finditer(r"<body\b|</body>", text[start:]):
        depth += 1 if t.group(0) == "<body" else -1
        if depth == 0:
            return text[start:start + t.end()]
    raise ValueError("対応する </body> が見つかりません")


def reindent(block, level):
    lines = block.split("\n")
    rest = [l for l in lines[1:] if l.strip()]
    base = min((len(l) - len(l.lstrip(" ")) for l in rest), default=0)
    out = [" " * (4 * level) + lines[0].lstrip()]
    for l in lines[1:]:
        if not l.strip():
            out.append("")
            continue
        cur = len(l) - len(l.lstrip(" "))
        out.append(" " * (4 * level + max(cur - base, 0)) + l.lstrip(" "))
    for k in range(len(out) - 1, -1, -1):
        if out[k].strip() == "</body>":
            out[k] = " " * (4 * level) + "</body>"
            break
    return "\n".join(out)


def build_worldbody(keep, info, hand_block):
    n = len(keep)
    first, last = info["first_x"], info["last_x"]
    d = (last - first) / (n - 1)
    pad = lambda lv: " " * (4 * lv)
    out = ["<worldbody>\n",
           f"{pad(2)}<!-- 関節は等間隔: 最初の関節 x={first:g}, 最後の関節 x={last:g}, 間隔 {d:.4f} m -->\n",
           f'{pad(2)}<body name="base" pos="{info["base_pos"]}">\n\n', f"{pad(3)}<!-- Base Plate -->\n"]
    for g in info["base_geoms"]:
        out.append(f"{pad(3)}<geom {attrs(g)}/>\n")
    out.append("\n")
    level = 3
    for i, key in enumerate(keep):
        sp = info["joints"][key]
        pos = first if i == 0 else d
        out.append(f'{pad(level)}<!-- Motor {sp["n"]} : {LABELS.get(key, key)} -->\n')
        out.append(f'{pad(level)}<body name="motor{sp["n"]}" pos="{pos:.6g} 0 0">\n')
        out.append(f'{pad(level + 1)}<joint name="joint_{key}" type="hinge" axis="{sp["axis"]}" range="{sp["range"]}" limited="true"/>\n')
        out.append(f'{pad(level + 1)}<geom {attrs(sp["motor"])}/>\n')
        if i < n - 1:
            out.append(f'{pad(level + 1)}<geom name="link{i + 1}" type="cylinder" pos="{d / 2:.6g} 0 0" '
                       f'size="{info["link_radius"]:g} {d / 2:.6g}" quat="0.7071 0 0.7071 0" '
                       f'mass="{info["link_mass_per_m"] * d:.4f}" rgba="{LINK_RGBA[i % len(LINK_RGBA)]}"/>\n')
        out.append("\n")
        level += 1
    out.append(f"{pad(level)}<!-- Hand (v4 のグリッパーをそのまま取り付ける) -->\n")
    out.append(reindent(hand_block, level) + "\n")
    for _ in range(n):
        level -= 1
        out.append(f"{pad(level)}</body>\n")
    out.append(f"{pad(2)}</body>\n")
    out.append("    </worldbody>")
    return "".join(out)


def build_actuators(keep, info, gains, motor7_text):
    out = ["<actuator>\n\n"]
    for key in keep:
        sp = info["joints"][key]
        kp, kv = gains[key]
        out.append(f'        <position name="motor{sp["n"]}"\n'
                   f'                  joint="joint_{key}"\n'
                   f'                  kp="{kp:.3f}"\n'
                   f'                  kv="{kv:.3f}"\n'
                   f'                  ctrlrange="{sp["range"]}"\n'
                   f'                  ctrllimited="true"/>\n\n')
    out.append("        " + motor7_text.strip() + "\n\n    </actuator>")
    return "".join(out)


def make_variant(src_text, info, name, keep):
    n = len(keep)
    d = (info["last_x"] - info["first_x"]) / (n - 1)
    for k in keep:
        if k not in info["joints"]:
            raise ValueError(f"関節 {k} が元のモデルにありません。あるのは {info['order']}")
    hand_block = extract_block(src_text, "hand")
    ws_new = build_worldbody(keep, info, hand_block)
    s = re.sub(r"<worldbody>.*</worldbody>", lambda m: ws_new, src_text, count=1, flags=re.S)

    gains = compute_gains(s)                                   # 新しい形状でゲインを計算
    m7 = re.search(r"<!-- Motor 7.*?<position name=\"motor7\".*?/>", s, re.S)
    if not m7:
        raise ValueError("motor7 が見つかりません")
    act_new = build_actuators(keep, info, gains, m7.group(0))
    s = re.sub(r"<actuator>.*?</actuator>", lambda m: act_new, s, count=1, flags=re.S)

    suffix = name.replace("SRL_", "").replace(".xml", "")
    s = re.sub(r'<mujoco model="[^"]*">',
               f'<mujoco model="SRL_{n}DOF_{suffix}">\n'
               f'    <!-- {n}自由度版。SRL_v4.xml を元に、関節 {", ".join(keep)} を {d:.4f} m 間隔で配置。\n'
               f'         腕の全長(最後の関節 x={info["last_x"]:g} + ハンドまで {info["hand_offset"]:g} m)は元のモデルと同じ。 -->',
               s, count=1)
    return s, d, gains


def make_candidate(src_text, info, seq):
    """軸の並び seq (例 'XZYXY') の5自由度モデルを作る。モーターの大きさ・質量は、元のモデルの根元側から順に割り当てる"""
    n = len(seq)
    if n > len(info["order"]):
        raise ValueError("元のモデルの関節数より多い並びは作れません")
    joints, keep = {}, []
    for i, ax in enumerate(seq):
        src = info["joints"][info["order"][i]]
        motor = dict(src["motor"])
        motor["name"] = f"motor{i + 1}_body"
        motor.pop("quat", None)
        if AXIS_QUAT[ax]:
            motor["quat"] = AXIS_QUAT[ax]
        # 属性の順序を整える(name, type, size, quat, mass, rgba)
        order = [k for k in ("name", "type", "size", "quat", "mass", "rgba") if k in motor] + [k for k in motor if k not in ("name", "type", "size", "quat", "mass", "rgba")]
        motor = {k: motor[k] for k in order}
        key = f"j{i + 1}_{ax.lower()}"
        joints[key] = dict(n=i + 1, axis=AXIS_VEC[ax], range=src["range"], motor=motor)
        keep.append(key)
    info_c = dict(info)
    info_c["joints"], info_c["order"] = joints, keep
    return make_variant(src_text, info_c, f"SRL_c_{seq}.xml", keep)


def main():
    project_dir = Path(__file__).resolve().parent.parent
    models = project_dir / "models"
    src_text = (models / "SRL_v4.xml").read_text(encoding="utf-8")
    info = parse_source(src_text)
    reach = info["last_x"] - info["first_x"] + info["hand_offset"]
    print("元の SRL_v4.xml から読み取った寸法:")
    print(f"  関節: {info['order']}")
    print(f"  関節の位置 x = " + ", ".join(f"{info['x'][k]:.4f}" for k in info["order"]))
    print(f"  最初の関節 {info['first_x']:g} m / 最後の関節 {info['last_x']:g} m / ハンドまで {info['hand_offset']:g} m"
          f"  → 最初の関節からハンド根元まで {reach:.4f} m")
    print(f"  リンク: 半径 {info['link_radius']:g} m, {info['link_mass_per_m']:.3f} kg/m")

    # "--candidates" が指定されているときは、SRL_c_<並び>.xml を書き出す
    if "--candidates" in sys.argv:
        for seq, desc in CANDIDATES.items():
            s, d, gains = make_candidate(src_text, info, seq)
            name = f"SRL_c_{seq}.xml"
            (models / name).write_text(s, encoding="utf-8")
            print(f"\nwritten: {models / name}   {seq}  {desc}")
            print(f"   間隔 {d:.4f} m   ゲイン: " + ", ".join(f"{k} {v[0]:.2f}/{v[1]:.3f}" for k, v in gains.items()))
        return

    todo = dict(VARIANTS)
    if "--with-6dof" in sys.argv:
        todo.update(OPTIONAL)
    for name, keep in todo.items():
        s, d, gains = make_variant(src_text, info, name, keep)
        (models / name).write_text(s, encoding="utf-8")
        print(f"\nwritten: {models / name}   {len(keep)}自由度  間隔 {d:.4f} m")
        print("   ゲイン: " + ", ".join(f"{k} {gains[k][0]:.3f}/{gains[k][1]:.3f}" for k in keep))

    # 参考: 元の v4 のゲインが、いまの形状に合っているか
    print("\n(参考) 元の SRL_v4.xml の形状から計算したゲイン。 XML の kp/kv と大きく違うなら、v4 のゲインも更新してください:")
    for k, (kp, kv) in compute_gains(src_text).items():
        print(f"   {k:14s} kp {kp:9.3f}  kv {kv:7.3f}")


if __name__ == "__main__":
    main()