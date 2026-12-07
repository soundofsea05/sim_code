"""
SRL_v4.xml を元に、関節数を減らした腕のモデルを作る。

  SRL_v4.1.xml : 5自由度  (hand_yaw を削除)
  SRL_v4.2.xml : 4自由度  (hand_yaw, hand_roll を削除)

条件:
  ・アーム全体の長さは v4 と同じ(最初の関節 x=0.08、最後の関節 x=1.09、そこからハンドまで 0.025)
  ・残した関節は、最初と最後の関節の間に等間隔で並べる
  ・関節の間は、長さ=間隔 のリンクでつなぐ(質量は長さに比例)
  ・ハンド(グリッパー)は v4 のものをそのまま、最後の関節に取り付ける

使い方:
  python generate_arm_variants.py             → models/ に SRL_v4.1.xml, SRL_v4.2.xml を書き出す
  python generate_arm_variants.py --with-6dof → 6自由度を等間隔にした SRL_v4_equal6.xml も書き出す
                                                (6/5/4自由度を、同じ条件(等間隔)で比べたいとき用)
別の組み合わせを作りたいときは、下の VARIANTS に、残す関節を書く。
"""
import re
import sys
from pathlib import Path

# =====================================
# 設定
# =====================================
FIRST_JOINT_X = 0.08      # 最初の関節の位置 [m] (v4 と同じ)
LAST_JOINT_X = 1.09       # 最後の関節の位置 [m] (v4 の手首の最終関節と同じ。ここからハンドまで 0.025 m)
LINK_RADIUS = 0.02
LINK_MASS_PER_M = 0.07 / 0.3     # リンクの質量 [kg/m] (v4: 0.3 m で 0.07 kg)

# 関節の仕様(v4 と同じ。どのモデルでも、残した関節はこの仕様で作る)
#   番号は v4 での関節の番号(モーター名 motorN に使う)
JOINTS = {
    "shoulder_roll": dict(n=1, label="Shoulder Roll (X-axis)", axis="1 0 0", size="0.05 0.03",
                          quat="0.7071 0 0.7071 0", mass=0.85, rgba="0.9 0.2 0.2 1"),
    "shoulder_yaw":  dict(n=2, label="Shoulder Yaw (Z-axis)", axis="0 0 1", size="0.05 0.03",
                          quat=None, mass=0.85, rgba="1 0.5 0.1 1"),
    "elbow_pitch":   dict(n=3, label="Elbow Pitch (Y-axis)", axis="0 1 0", size="0.04 0.035",
                          quat="0.7071 0.7071 0 0", mass=0.75, rgba="1 0.85 0.1 1"),
    "hand_roll":     dict(n=4, label="Hand Roll (X-axis)", axis="1 0 0", size="0.025 0.025",
                          quat="0.7071 0 0.7071 0", mass=0.35, rgba="0.2 0.8 0.3 1"),
    "hand_pitch":    dict(n=5, label="Hand Pitch (Y-axis)", axis="0 1 0", size="0.025 0.025",
                          quat="0.7071 0.7071 0 0", mass=0.35, rgba="0.2 0.4 1 1"),
    "hand_yaw":      dict(n=6, label="Hand Yaw (Z-axis)", axis="0 0 1", size="0.025 0.025",
                          quat=None, mass=0.19, rgba="0.9 0.3 0.8 1"),
}
LINK_RGBA = ["0.8 0.65 0.3 1", "0.3 0.7 0.6 1", "0.6 0.6 0.65 1", "0.7 0.5 0.7 1", "0.5 0.7 0.9 1"]

# 作るモデル: ファイル名 -> 残す関節(腕の根元から先端の順)
VARIANTS = {
    "SRL_v4.1.xml": ["shoulder_roll", "shoulder_yaw", "elbow_pitch", "hand_roll", "hand_pitch"],
    "SRL_v4.2.xml": ["shoulder_roll", "shoulder_yaw", "elbow_pitch", "hand_pitch"],
}
OPTIONAL = {
    "SRL_v4_equal6.xml": ["shoulder_roll", "shoulder_yaw", "elbow_pitch", "hand_roll", "hand_pitch", "hand_yaw"],
}

# 位置サーボのゲイン (kp, kv)。 calculate_gains.py の方法(全姿勢の最大慣性・固有振動数2Hz・臨界減衰)で計算した値。
# ここに無いモデルを作ったときは v4 の値を使うので、calculate_gains.py で計算し直すこと。
GAINS = {
    "SRL_v4.1.xml": {"shoulder_roll": (124.151, 19.759), "shoulder_yaw": (126.723, 20.169), "elbow_pitch": (54.204, 8.627), "hand_roll": (1.831, 0.291), "hand_pitch": (1.809, 0.288)},
    "SRL_v4.2.xml": {"shoulder_roll": (95.998, 15.279), "shoulder_yaw": (98.081, 15.61), "elbow_pitch": (25.857, 4.115), "hand_pitch": (1.809, 0.288)},
    "SRL_v4_equal6.xml": {"shoulder_roll": (135.158, 21.511), "shoulder_yaw": (136.123, 21.665), "elbow_pitch": (71.876, 11.439), "hand_roll": (11.142, 1.773), "hand_pitch": (11.158, 1.776), "hand_yaw": (1.801, 0.287)},
}

V4_GAINS = {
    "shoulder_roll": (190.012, 30.241), "shoulder_yaw": (191.178, 30.427), "elbow_pitch": (80.148, 12.756),
    "hand_roll": (19.226, 3.060), "hand_pitch": (19.258, 3.065), "hand_yaw": (1.801, 0.287),
}


# =====================================
# XML の組み立て
# =====================================
def extract_block(text, name):
    """<body name="name"> ... </body> のブロック全体(入れ子を数えて、対応する終了タグまで)"""
    m = re.search(r'<body name="%s"' % name, text)
    if not m:
        raise ValueError(f"body {name} が見つかりません")
    start = m.start()
    depth = 0
    for t in re.finditer(r'<body\b|</body>', text[start:]):
        depth += 1 if t.group(0) == '<body' else -1
        if depth == 0:
            return text[start:start + t.end()]
    raise ValueError("対応する </body> が見つかりません")


def reindent(block, level):
    """ブロックのインデントを、level 段(1段=4スペース)に揃える"""
    lines = block.split("\n")
    # 1行目はタグの途中から始まっているので、2行目以降の最小インデントを基準にする
    rest = [l for l in lines[1:] if l.strip()]
    base = min((len(l) - len(l.lstrip(" ")) for l in rest), default=0) if rest else 0
    # 1行目(<body ...>)の元のインデントは、2行目以降の最小インデントと同じか1段浅い
    out = [" " * (4 * level) + lines[0].lstrip()]
    first_child_indent = base
    for l in lines[1:]:
        if not l.strip():
            out.append("")
            continue
        cur = len(l) - len(l.lstrip(" "))
        out.append(" " * (4 * level + max(cur - first_child_indent, 0)) + l.lstrip(" "))
    # 最後の </body> は1段浅く
    for k in range(len(out) - 1, -1, -1):
        if out[k].strip() == "</body>":
            out[k] = " " * (4 * level) + "</body>"
            break
    return "\n".join(out)


def build_worldbody(keep, hand_block):
    n = len(keep)
    d = (LAST_JOINT_X - FIRST_JOINT_X) / (n - 1)
    pad = lambda lv: " " * (4 * lv)
    out = []
    out.append("<worldbody>\n")
    out.append(f"{pad(2)}<!-- 関節は等間隔: 最初の関節 x={FIRST_JOINT_X}, 最後の関節 x={LAST_JOINT_X}, 間隔 {d:.4f} m -->\n")
    out.append(f'{pad(2)}<body name="base" pos="0 0 0.85">\n\n')
    out.append(f'{pad(3)}<!-- Base Plate -->\n')
    out.append(f'{pad(3)}<geom name="base_plate" type="box" pos="-0.04 0 0" size="0.04 0.18 0.25" rgba="0.25 0.25 0.28 1"/>\n\n')
    level = 3
    for i, key in enumerate(keep):
        sp = JOINTS[key]
        pos = FIRST_JOINT_X if i == 0 else d
        out.append(f'{pad(level)}<!-- Motor {sp["n"]} : {sp["label"]} -->\n')
        out.append(f'{pad(level)}<body name="motor{sp["n"]}" pos="{pos:.6g} 0 0">\n')
        out.append(f'{pad(level + 1)}<joint name="joint_{key}" type="hinge" axis="{sp["axis"]}" range="-3.14 3.14" limited="true"/>\n')
        quat = f' quat="{sp["quat"]}"' if sp["quat"] else ""
        out.append(f'{pad(level + 1)}<geom name="motor{sp["n"]}_body" type="cylinder" size="{sp["size"]}"{quat} '
                   f'mass="{sp["mass"]}" rgba="{sp["rgba"]}"/>\n')
        if i < n - 1:
            out.append(f'{pad(level + 1)}<geom name="link{i + 1}" type="cylinder" pos="{d / 2:.6g} 0 0" '
                       f'size="{LINK_RADIUS} {d / 2:.6g}" quat="0.7071 0 0.7071 0" mass="{LINK_MASS_PER_M * d:.4f}" '
                       f'rgba="{LINK_RGBA[i % len(LINK_RGBA)]}"/>\n')
        out.append("\n")
        level += 1
    out.append(f'{pad(level)}<!-- Hand (v4 のグリッパーをそのまま取り付ける) -->\n')
    out.append(reindent(hand_block, level) + "\n")
    for _ in range(n):
        level -= 1
        out.append(f'{pad(level)}</body>\n')
    out.append(f'{pad(2)}</body>\n')
    out.append("    </worldbody>")
    return "".join(out)


def build_actuators(keep, gains, motor7_text):
    out = ["<actuator>\n\n"]
    for key in keep:
        sp = JOINTS[key]
        kp, kv = gains[key]
        out.append(f'        <position name="motor{sp["n"]}"\n'
                   f'                  joint="joint_{key}"\n'
                   f'                  kp="{kp:g}"\n'
                   f'                  kv="{kv:g}"\n'
                   f'                  ctrlrange="-3.14 3.14"\n'
                   f'                  ctrllimited="true"/>\n\n')
    out.append("        " + motor7_text.strip() + "\n\n    </actuator>")
    return "".join(out)


def make_variant(src_text, name, keep):
    n = len(keep)
    d = (LAST_JOINT_X - FIRST_JOINT_X) / (n - 1)
    hand_block = extract_block(src_text, "hand")
    ws_new = build_worldbody(keep, hand_block)
    s = re.sub(r"<worldbody>.*</worldbody>", lambda m: ws_new, src_text, count=1, flags=re.S)

    m7 = re.search(r'<!-- Motor 7.*?<position name="motor7".*?/>', s, re.S)
    if not m7:
        raise ValueError("motor7 が見つかりません")
    gains = {k: GAINS.get(name, {}).get(k, V4_GAINS[k]) for k in keep}
    act_new = build_actuators(keep, gains, m7.group(0))
    s = re.sub(r"<actuator>.*?</actuator>", lambda m: act_new, s, count=1, flags=re.S)

    suffix = name.replace("SRL_", "").replace(".xml", "")
    s = re.sub(r'<mujoco model="[^"]*">',
               f'<mujoco model="SRL_{n}DOF_{suffix}">\n'
               f'    <!-- {n}自由度版。SRL_v4.xml を元に、関節 {", ".join(keep)} を {d:.4f} m 間隔で配置。\n'
               f'         腕の全長(最後の関節 x={LAST_JOINT_X} + ハンドまで 0.025 m)は v4 と同じ。 -->',
               s, count=1)
    return s, d, gains


def main():
    project_dir = Path(__file__).resolve().parent.parent
    models = project_dir / "models"
    src_path = models / "SRL_v4.xml"
    if len(sys.argv) > 1 and not sys.argv[1].startswith("--"):
        models = Path(sys.argv[1]).parent if Path(sys.argv[1]).suffix == ".xml" else Path(sys.argv[1])
    src_text = src_path.read_text(encoding="utf-8")
    todo = dict(VARIANTS)
    if "--with-6dof" in sys.argv:
        todo.update(OPTIONAL)
    for name, keep in todo.items():
        s, d, gains = make_variant(src_text, name, keep)
        (models / name).write_text(s, encoding="utf-8")
        print(f"written: {models / name}   {len(keep)}自由度  間隔 {d:.4f} m  関節 x = "
              + ", ".join(f"{FIRST_JOINT_X + i * d:.4f}" for i in range(len(keep))))
        if name not in GAINS:
            print("   ※ ゲインは v4 の値です。 calculate_gains.py で計算し直してください")


if __name__ == "__main__":
    main()