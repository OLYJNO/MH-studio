"""Bake the Rise v48 chain against a static GLB or one of its animations."""

import argparse
import math
import sys

from chain import Chain
from legacy_chain_bake import Binding, bake_glb
from artifact_output import same_output


def rise_bindings(chain, rig, damping):
    settings = {setting.id: setting for setting in chain.settings}
    bindings = []
    missing = []
    for group in chain.groups:
        matches = rig.names.get(group.name, [])
        nodes = []
        node = matches[0] if len(matches) == 1 else -1
        while node >= 0 and len(nodes) < group.node_count:
            nodes.append(node)
            node = rig.parents[node]
        if len(nodes) != group.node_count or len(nodes) < 2:
            missing.append(group.name)
            continue
        setting = settings.get(group.setting_id)
        spring = max(0., setting.spring_force) if setting and math.isfinite(setting.spring_force) else 0.
        limits = tuple(node.angle_limit if node.angle_mode else 0. for node in group.nodes)
        bindings.append(Binding(tuple(reversed(nodes)), damping, 12. + min(spring * 120., 36.), limits=limits))
    if missing:
        print('未绑定 Rise 链组：' + ', '.join(missing))
    return bindings, missing


def bake(model_glb, chain_path, out_glb, frames=None, fps=30.0, gravity=9.8, damping=0.9, *, clip=None):
    if same_output(chain_path, out_glb):
        raise ValueError('烘焙输出不能覆盖物理链输入')
    if not math.isfinite(damping) or not 0 <= damping <= 1:
        raise ValueError('阻尼需在 0 到 1 之间')
    chain = Chain(chain_path)
    return bake_glb(model_glb, out_glb, lambda rig: rise_bindings(chain, rig, damping), 'physics_chain',
                    frames=frames, fps=fps, clip=clip, gravity=gravity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['bake'])
    parser.add_argument('model')
    parser.add_argument('chain')
    parser.add_argument('output')
    parser.add_argument('--frames', type=int)
    parser.add_argument('--fps', type=float, default=30.)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--clip', type=int)
    source.add_argument('--static', action='store_true')
    args = parser.parse_args()
    try:
        bake(args.model, args.chain, args.output, args.frames, args.fps,
             clip='static' if args.static else args.clip)
    except (OSError, ValueError, IndexError, KeyError) as exc:
        print(f'Rise 烘焙失败：{exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
