"""Inspect and bake MHW CTC v28 chains using their MOD3 bone function IDs."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import struct
import sys


HEADER_SIZE = 80
CHAIN_SIZE = 80
BONE_SIZE = 112


@dataclass(frozen=True)
class Chain:
    index: int
    bone_functions: tuple[int, ...]
    limits: tuple[float, ...]
    damping: float
    spring: float


class Ctc:
    def __init__(self, path):
        self.data = b = Path(path).read_bytes()
        if len(b) < HEADER_SIZE or b[:4] != b'CTC\0':
            raise ValueError('缺少完整 CTC 文件头')
        self.version, = struct.unpack_from('<I', b, 4)
        if self.version != 28:
            raise ValueError(f'未支持的 CTC 版本 {self.version}')
        self.chain_count, self.bone_count = struct.unpack_from('<II', b, 16)
        self.update_ticks, = struct.unpack_from('<f', b, 28)
        self.global_damping, = struct.unpack_from('<f', b, 48)
        bone_offset = HEADER_SIZE + CHAIN_SIZE * self.chain_count
        if bone_offset + BONE_SIZE * self.bone_count > len(b):
            raise ValueError(f'CTC 表截断（{self.chain_count} 组，{self.bone_count} 节点）')
        self.chains = []
        start = 0
        for i in range(self.chain_count):
            offset = HEADER_SIZE + i * CHAIN_SIZE
            count, = struct.unpack_from('<I', b, offset)
            damping, = struct.unpack_from('<f', b, offset + 48)
            spring, = struct.unpack_from('<f', b, offset + 56)
            end = start + count
            if end > self.bone_count:
                raise ValueError(f'CTC 链 {i} 的节点数超出节点表')
            functions = tuple(struct.unpack_from('<I', b, bone_offset + j * BONE_SIZE + 72)[0]
                              for j in range(start, end))
            limits = tuple(struct.unpack_from('<f', b, bone_offset + j * BONE_SIZE + 84)[0]
                           for j in range(start, end))
            self.chains.append(Chain(i, functions, limits, damping, spring))
            start = end
        if start != self.bone_count:
            raise ValueError(f'CTC 节点数不符：声明 {self.bone_count}，分组共 {start}')

    def inspect(self):
        def finite(value, digits):
            return round(value, digits) if math.isfinite(value) else None

        return {'version': self.version, 'chainCount': self.chain_count, 'boneCount': self.bone_count,
                'updateTicks': finite(self.update_ticks, 5), 'globalDamping': finite(self.global_damping, 4),
                'chains': [{'i': c.index, 'bones': len(c.bone_functions), 'boneFunctions': list(c.bone_functions),
                            'damping': finite(c.damping, 4), 'spring': finite(c.spring, 4)} for c in self.chains]}


def ctc_bindings(ctc, rig):
    from legacy_chain_bake import Binding

    nodes_by_function = {}
    for i, node in enumerate(rig.nodes):
        extras = node.get('extras')
        bone_function = extras.get('boneFunction') if isinstance(extras, dict) else None
        match = re.fullmatch(r'B\d+_fn(-?\d+)', node.get('name', ''))
        if type(bone_function) is not int and match:
            bone_function = int(match[1])
        if type(bone_function) is int:
            nodes_by_function.setdefault(bone_function & 0xffffffff, []).append(i)
    bindings = []
    skipped = []
    for chain in ctc.chains:
        matches = [nodes_by_function.get(function, []) for function in chain.bone_functions]
        if not matches or any(len(nodes) != 1 for nodes in matches):
            skipped.append(chain.index)
            continue
        nodes = tuple(row[0] for row in matches)
        if any(rig.parents[child] != parent for parent, child in zip(nodes, nodes[1:])):
            skipped.append(chain.index)
            continue
        damping = 0.95 - min(max(chain.damping, 0.), 1.) * 0.25 if math.isfinite(chain.damping) else 0.9
        spring = max(0., chain.spring) if math.isfinite(chain.spring) else 0.
        bindings.append(Binding(nodes, damping, 12. + min(spring * 120., 36.),
                                virtual_tip=len(nodes) == 1, limits=chain.limits))
    if skipped:
        print('未绑定 CTC 链组（骨功能号或层级不符）：' + ', '.join(map(str, skipped)))
    return bindings, skipped


def bake_ctc(model_glb, ctc_path, out_glb, frames=None, fps=30., *, clip=None):
    from legacy_chain_bake import bake_glb
    from artifact_output import same_output

    if same_output(ctc_path, out_glb):
        raise ValueError('烘焙输出不能覆盖 CTC 输入')
    ctc = Ctc(ctc_path)
    return bake_glb(model_glb, out_glb, lambda rig: ctc_bindings(ctc, rig), 'phys_ctc', frames=frames, fps=fps, clip=clip)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    inspect = commands.add_parser('inspect')
    inspect.add_argument('ctc')
    bake = commands.add_parser('bake')
    for name in ('model', 'ctc', 'output'):
        bake.add_argument(name)
    bake.add_argument('--frames', type=int)
    bake.add_argument('--fps', type=float, default=30.)
    source = bake.add_mutually_exclusive_group()
    source.add_argument('--clip', type=int)
    source.add_argument('--static', action='store_true')
    args = parser.parse_args()
    try:
        if args.command == 'inspect':
            print(json.dumps(Ctc(args.ctc).inspect(), ensure_ascii=False, indent=1))
        else:
            bake_ctc(args.model, args.ctc, args.output, args.frames, args.fps,
                     clip='static' if args.static else args.clip)
    except (OSError, ValueError, IndexError, KeyError) as exc:
        print(f'CTC 失败：{exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
