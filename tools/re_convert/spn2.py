"""MHW `.spn2`（SpringBone 链定义）解析器。

结构是逆向出来的（36 个样本全部吻合）：

  header 16 字节
    4B   magic = 01 10 09 18
    u32  v1        = 14
    f32  gravity   = 3.0
    u32  count     = 链数

  每条链 24 字节
    u32  boneFunction   链的起始骨骼（对应 glTF 节点名 B###_fn###）
    u32  segments       固定 3（疑似版本/段数上限）
    u32  flag           1 或 3（1 = 单链，3 = 带分支/更硬的链）
    f32  stiffness      90 / 15 / 10
    f32  damping        0.1
    f32  gravity        5 / 10

用法：
    python tools/re_convert/spn2.py <x.spn2> [--json out.json] [--mod3 x.mod3]
"""

import argparse
import json
import os
import struct
import sys

MAGIC = b"\x01\x10\x09\x18"


def parse(path):
    b = open(path, "rb").read()
    if len(b) < 16 or b[:4] != MAGIC:
        raise ValueError(f"不是 spn2（magic={b[:4].hex()}）")
    v1, gravity, count = struct.unpack_from("<IfI", b, 4)
    if count == 0 or (len(b) - 16) != count * 24:
        raise ValueError(
            f"结构不匹配: size={len(b)} count={count} 期望={16 + count * 24}")
    chains = []
    for i in range(count):
        bone, segs, flag, stiff, damp, grav = struct.unpack_from("<IIIf ff", b, 16 + i * 24)
        chains.append({
            "bone": int(bone),
            "segments": int(segs),
            "flag": int(flag),
            "stiffness": round(float(stiff), 4),
            "damping": round(float(damp), 4),
            "gravity": round(float(grav), 4),
        })
    return {"file": os.path.basename(path), "version": v1,
            "gravity": round(float(gravity), 4), "count": count, "chains": chains}


def fn_to_node_map(mod3_path):
    """把 mod3 的 boneFunction 映射到转换后的节点名 B###_fn###。"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import convert as C
    model = C.load_mod3(mod3_path)
    out = {}
    for i, b in enumerate(model.Skeleton.Skeleton):
        out[int(b.boneFunction)] = f"B{i:03d}_fn{int(b.boneFunction)}"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spn2")
    ap.add_argument("--json", default=None, help="输出 JSON 路径")
    ap.add_argument("--mod3", default=None, help="附带把 boneFunction 映射成节点名")
    args = ap.parse_args()

    data = parse(args.spn2)
    if args.mod3:
        m = fn_to_node_map(args.mod3)
        for c in data["chains"]:
            c["node"] = m.get(c["bone"], "")
    print(f"{data['file']}: version={data['version']} gravity={data['gravity']} "
          f"chains={data['count']}")
    print(f"{'#':>2} {'bone':>5} {'node':16} {'segs':>4} {'flag':>4} "
          f"{'stiff':>6} {'damp':>5} {'grav':>5}")
    for i, c in enumerate(data["chains"]):
        print(f"{i:>2} {c['bone']:>5} {c.get('node', ''):16} {c['segments']:>4} "
              f"{c['flag']:>4} {c['stiffness']:>6.1f} {c['damping']:>5.2f} "
              f"{c['gravity']:>5.1f}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        print(f"Wrote {args.json}")


if __name__ == "__main__":
    main()
