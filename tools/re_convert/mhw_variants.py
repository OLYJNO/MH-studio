"""Optional World sidecars. Only export alternatives supported by the source."""
from collections import defaultdict
import os
import struct

from preview_inputs import record_file


def _read(path, limit):
    if not record_file(path):
        return None
    with open(path, "rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError("sidecar too large")
    return data


def _mpi_pairs(data, damaged):
    """MPI v9 groups link visibility IDs. Do not infer pairs from order or flag polarity."""
    version, magic, count = struct.unpack_from("<I4sI", data, 4)
    if version != 9 or magic != b"MPI\0" or count > 512 or 16 + count * 20 > len(data):
        raise ValueError("unknown MPI parts table")
    groups = defaultdict(list)
    seen = set()
    for i in range(count):
        tag, _, vis, _, group = struct.unpack_from("<5I", data, 16 + i * 20)
        if tag != 0x48FE9635 or vis in seen:
            raise ValueError("ambiguous MPI part")
        groups[group].append(vis)
        seen.add(vis)
    result = {}
    for ids in groups.values():
        for broken in set(ids) & damaged:
            # Multi-state groups can contain several independent pairs.
            if 200 <= broken < 250 and broken - 100 in ids and broken - 100 not in damaged:
                result[broken] = broken - 100
            elif len(ids) == 2:
                other, = (v for v in ids if v != broken)
                if other not in damaged and 0 < other < 200 and other != 90:
                    result[broken] = other
    return result


def damage_pairs(mod3_path, model, lod, damage_ids):
    """Map known alternatives. A missing pair never removes a part from the export."""
    by_vis = defaultdict(set)
    for part in model.MeshParts:
        h = part.Header
        if h.lod in (lod, 0xffff):
            by_vis[int(h.visibleCondition)].add(int(h.materialIdx))
    damaged = {vis for vis, mats in by_vis.items()
               if 200 <= vis < 250 or (vis not in (0, 90) and mats & damage_ids)}
    if not damaged:
        return {}
    try:
        data = _read(os.path.splitext(mod3_path)[0] + ".mpi", 1024 * 1024)
        if data is None:
            # Older extractions omitted MPI. Require a non-damage cap too.
            pairs = {v: v - 100 for v in damaged
                     if 200 <= v < 250 and by_vis[v] - damage_ids
                     and by_vis[v] & damage_ids}
        else:
            pairs = _mpi_pairs(data, damaged)
    except (ValueError, OSError, struct.error) as exc:
        print(f"  ! skip damage pairing: {exc}")
        return {}
    return {v: n for v, n in pairs.items() if n in by_vis and n not in damaged}


def _timeline_colors(data, target):
    # Only accept single-key EM105 material colors. A multi-key track needs a
    # player and must not be represented by an arbitrary first frame.
    if data[:4] != b"timl":
        raise ValueError("bad TIML header")
    def rows(offset, stride, limit):
        start, count = struct.unpack_from("<QQ", data, offset)
        if count > limit or start + count * stride > len(data):
            raise ValueError("bad TIML table")
        return range(start, start + count * stride, stride)
    colors = []
    for index, pointer in enumerate(rows(16, 8, 512)):
        offset, = struct.unpack_from("<Q", data, pointer)
        if not offset:
            continue
        for group in rows(offset, 24, 64):
            family, = struct.unpack_from("<I", data, group + 16)
            if family != 0x193C8B34:  # nDraw::MaterialAnimation::EM105_Mt
                continue
            fields = {}
            for track in rows(group, 24, 64):
                key, count, name, kind = struct.unpack_from("<QQII", data, track)
                if count != 1 or key + 20 > len(data) or name in fields:
                    break
                if name == 0x2BD52F93 and kind == 1:  # mId
                    fields[name], = struct.unpack_from("<I", data, key)
                elif name == 0xA01B7821 and kind == 3:  # mEmissiveMapFactor
                    fields[name] = data[key:key+4].hex()
                else:
                    break
            else:
                if fields.get(0x2BD52F93) == target and 0xA01B7821 in fields:
                    colors.append({"slot": index, "rgba": fields[0xA01B7821]})
    return colors


def emission_profile(mod3_path, info):
    """Neutral preview for the untextured volume. Textured EM105 parts use normal PBR."""
    if (not info or info.get("shader") != "CBMhMaterialEM105Local"
            or info.get("properties_status") != "complete"
            or info.get("entries_status") != "complete"):
        return None
    tex = info["textures"]
    p = info["properties"]
    if (tex.get("tAlbedoMap") != "null_white" or tex.get("tEmissiveMap") != "null_white"
            or tex.get("tNormalMap") != "null_NM" or tex.get("tRMTMap") != "null_RMT"
            or p.get("bEmissive") is not False or p.get("fRefractionBlend") != 0
            or not 0 < p.get("fVolumeBlend", 0) <= 1):
        return None
    lo, hi = info["alpha_flag"]
    target = (lo | hi << 8) >> 2
    colors = []
    try:
        data = _read(os.path.splitext(mod3_path)[0] + ".timl", 4 * 1024 * 1024)
        if data is not None:
            colors = _timeline_colors(data, target)
    except (OSError, ValueError, struct.error) as exc:
        print(f"  ! skip TIML colors: {exc}")
    return {"shader": info["shader"], "target": target, "colors": colors,
            "volumeBlend": round(p["fVolumeBlend"], 5), "refractionBlend": 0,
            "emissiveEnabled": False, "emissiveFactor": p.get("fEmissiveMapFactor")}
