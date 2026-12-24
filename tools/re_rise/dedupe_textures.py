"""合并 glb 里内容完全相同的 image（bake 时每个材质各生成一份，实际字节一样）。

用法：python dedupe_textures.py <in.glb> <out.glb>
"""
import os
from pathlib import Path
import shutil
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "re_convert"))
from artifact_output import read_complete_glb, same_output, staging_dir, write_aligned_glb


def read_glb(p):
    g = read_complete_glb(p)
    with open(p, "rb") as source:
        source.seek(12)
        length = struct.unpack("<I", source.read(4))[0]
        source.seek(20 + length + 8)
        return g, bytearray(source.read())


def write_glb(g, bd, p):
    write_aligned_glb(g, bd, p)


def copy_glb(src, dst, g, bd):
    if len(bd) % 4:
        write_glb(g, bd, dst)
    else:
        with staging_dir(Path(dst).absolute().parent) as work:
            candidate = work / "model.glb"
            shutil.copyfile(src, candidate)
            read_complete_glb(candidate, strict_alignment=True)
            os.replace(candidate, dst)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    if same_output(src, dst):
        raise ValueError("去重输出不能覆盖源 GLB")
    g, bd = read_glb(src)
    imgs = g.get("images", [])
    if not imgs:
        print("没有 image，仅检查容器边界")
        copy_glb(src, dst, g, bd)
        return

    # 1) 算每个 image 的内容 hash
    import hashlib
    seen = {}          # hash -> 第一个 image 的索引
    remap = {}         # 旧 image 索引 -> 新 image 索引
    new_imgs = []
    for i, img in enumerate(imgs):
        bv = g["bufferViews"][img["bufferView"]]
        off = bv.get("byteOffset", 0)
        ln = bv["byteLength"]
        h = hashlib.sha1(bd[off:off + ln]).hexdigest()
        if h in seen:
            remap[i] = seen[h]
        else:
            seen[h] = i
            remap[i] = i
            new_imgs.append(img)

    if len(new_imgs) == len(imgs):
        print("没有重复 image（%d 个），仅检查容器边界" % len(imgs))
        copy_glb(src, dst, g, bd)
        return

    # 2) 重映射 texture 的 source
    new_tex = []
    for t in g.get("textures", []):
        src_i = t.get("source")
        t2 = dict(t)
        if src_i is not None:
            t2["source"] = remap[src_i]
        new_tex.append(t2)

    # 3) image 索引重映射（new_imgs 的顺序按首次出现）
    img_new_index = {}
    k = 0
    for i, img in enumerate(imgs):
        if remap[i] == i:
            img_new_index[i] = k
            k += 1
    for t in new_tex:
        if t.get("source") is not None:
            # remap 后 source 是旧索引，且该旧索引是"首次出现"的那个
            t["source"] = img_new_index[remap[t["source"]]]

    g["images"] = new_imgs
    g["textures"] = new_tex
    print("image %d -> %d（省 %d 个）" % (len(imgs), len(new_imgs), len(imgs) - len(new_imgs)))

    # 4) 重写 bin：只保留被 accessors / images 引用的 bufferView
    used_bv = set()
    for a in g.get("accessors", []):
        if "bufferView" in a:
            used_bv.add(a["bufferView"])
    for img in g["images"]:
        used_bv.add(img["bufferView"])
    for m in g.get("meshes", []):
        for pr in m.get("primitives", []):
            for v in pr.get("attributes", {}).values():
                a = g["accessors"][v]
                if "bufferView" in a:
                    used_bv.add(a["bufferView"])
            if "indices" in pr:
                a = g["accessors"][pr["indices"]]
                if "bufferView" in a:
                    used_bv.add(a["bufferView"])

    old_bvs = g.get("bufferViews", [])
    new_bvs = []
    bv_remap = {}
    new_bin = bytearray()
    for i, bv in enumerate(old_bvs):
        if i not in used_bv:
            continue
        off = bv.get("byteOffset", 0)
        ln = bv["byteLength"]
        # 4 字节对齐
        while len(new_bin) % 4:
            new_bin.append(0)
        nb = dict(bv)
        nb["byteOffset"] = len(new_bin)
        nb["buffer"] = 0
        new_bin.extend(bd[off:off + ln])
        bv_remap[i] = len(new_bvs)
        new_bvs.append(nb)

    for a in g.get("accessors", []):
        if "bufferView" in a:
            a["bufferView"] = bv_remap[a["bufferView"]]
    for img in g["images"]:
        img["bufferView"] = bv_remap[img["bufferView"]]

    print("bufferView %d -> %d，bin %.1f -> %.1f MB"
          % (len(old_bvs), len(new_bvs), len(bd) / 1048576, len(new_bin) / 1048576))

    g["bufferViews"] = new_bvs
    g["buffers"] = [{"byteLength": len(new_bin)}]
    write_glb(g, new_bin, dst)
    print("WROTE", dst)


if __name__ == "__main__":
    main()
