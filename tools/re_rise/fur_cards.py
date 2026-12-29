"""Rise em071 display geometry. Leave the source cards intact for editing."""

import numpy as np

LOCK_STEPS = 8

def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _components(triangles, count):
    """Separate connected cards even where two islands reuse the same UVs."""
    parent = list(range(count))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, c in triangles:
        parent[root(b)] = root(a)
        parent[root(c)] = root(a)
    groups = {}
    for i, tri in enumerate(triangles):
        groups.setdefault(root(tri[0]), []).append(i)
    for indices in groups.values():
        yield triangles[indices]


def _dot(a, b):
    return (a * b).sum(axis=-1)


def _closest(x, triangles):
    """Barycentric coordinates on the nearest face, including its edges."""
    a, b, c = triangles.transpose(1, 0, 2)
    u, v, w = b - a, c - a, x - a
    n = np.cross(u, v)
    den = np.maximum(_dot(n, n), 1e-20)
    s = _dot(np.cross(w, v), n) / den
    t = _dot(np.cross(u, w), n) / den
    bary = np.stack([1-s-t, s, t], axis=-1)
    outside = (bary < 0).any(axis=1) | (den <= 1e-20)
    dist = np.where(outside, np.inf, _dot(n, w)**2 / den)
    for i in range(3):
        j = (i + 1) % 3
        edge = triangles[:, j] - triangles[:, i]
        delta = x - triangles[:, i]
        f = np.clip(_dot(edge, delta) / np.maximum(_dot(edge, edge), 1e-20), 0, 1)
        diff = delta - f[:, None] * edge
        d = _dot(diff, diff)
        take = d < dist
        bary[take] = 0
        bary[take, i], bary[take, j] = 1-f[take], f[take]
        dist[take] = d[take]
    return bary, np.sqrt(dist)


def _skin(indices, coeff, joints, weights):
    """Merge duplicate influences before keeping the four largest."""
    j = joints[indices].reshape(len(indices), -1)
    w = (weights[indices] * coeff[..., None]).reshape(j.shape)
    for k in range(1, j.shape[1]):
        same = j[:, :k] == j[:, k:k+1]
        duplicate = same.any(axis=1)
        rows = np.flatnonzero(duplicate)
        w[rows, same[rows].argmax(axis=1)] += w[rows, k]
        w[rows, k] = 0
    order = np.argsort(-w, axis=1, kind="stable")[:, :4]
    best = np.take_along_axis(w, order, axis=1)
    return np.take_along_axis(j, order, axis=1), best / np.maximum(best.sum(axis=1, keepdims=True), 1e-8)


class Support:
    """Index unbroken and damaged supports separately, keeping common surfaces."""

    def __init__(self, subs, names, indices, pos, joints, weights, scale):
        self.pos, self.joints, self.weights = pos, joints, weights
        self.scale = abs(scale)
        faces, groups, wing = [], [], []
        for group, sub in subs:
            mi = sub["materialIndex"]
            if mi >= len(names) or names[mi] not in ("em071_body", "em071_wing", "em071_damage"):
                continue
            start = sub["indexStart"]
            ids = indices[start:start+sub["numIndices"]].astype(np.int64) + sub["vertexStartIndex"]
            if not len(ids) or len(ids) % 3 or ids.max() >= len(pos):
                continue
            faces.append(ids.reshape(-1, 3))
            groups.extend([group["visconGroupId"]] * (len(ids)//3))
            if group["visconGroupId"] == 0 and names[mi] == "em071_wing":
                wing.append(faces[-1])
        self.wing = np.concatenate(wing) if wing else None
        self.faces = np.concatenate(faces) if faces else np.empty((0, 3), dtype=int)
        self.groups = np.asarray(groups)
        xyz = pos[self.faces]
        self.lower, self.upper = xyz.min(axis=1), xyz.max(axis=1)

    def visible(self, gid):
        # Groups 0..99 stay visible in both states. Never pin a common card
        # to a surface that disappears on a break.
        valid = self.groups < 100
        if gid >= 100:
            valid |= self.groups // 100 == gid // 100
        return valid

    def drape(self, gid, points, bones):
        """Closest compatible support for the free section of one card."""
        radius = 3 * self.scale
        ok = self.visible(gid)
        ok &= ((self.upper >= points.min(0)-radius) & (self.lower <= points.max(0)+radius)).all(axis=1)
        faces = self.faces[ok]
        if bones is not None:
            common = np.isin(self.joints[faces], bones) * self.weights[faces]
            faces = faces[common.sum(axis=2).max(axis=1) > .12]
        if not len(faces):
            return None
        xyz = self.pos[faces]
        lo, hi = xyz.min(axis=1), xyz.max(axis=1)
        targets, bary = [], []
        for point in points:
            delta = np.maximum(0, np.maximum(lo-point, point-hi))
            lower = _dot(delta, delta)
            # A corner of the nearest bounding box's triangle gives an
            # upper bound for pruning, including long thin wing triangles.
            bound = np.min(np.sum((xyz[lower.argmin()]-point)**2, axis=1))
            near = np.flatnonzero(lower <= max(lower.min(), bound))
            coeff, dist = _closest(point, xyz[near])
            k = dist.argmin()
            targets.append(faces[near[k]])
            bary.append(coeff[k])
        return np.asarray(targets), np.asarray(bary)

    def anchor(self, x, gid, bones):
        valid = self.visible(gid)
        radius = .85 * self.scale
        valid &= ((self.lower <= x+radius) & (self.upper >= x-radius)).all(axis=1)
        faces = self.faces[valid]
        if not len(faces):
            return None
        coeff, d = _closest(x, self.pos[faces])
        if self.joints is not None:
            common = np.isin(self.joints[faces], bones)
            overlap = _dot((common * self.weights[faces]).sum(axis=2), coeff)
            d[overlap < .12] = np.inf
            score = d + (1-overlap) * (.15*self.scale)
        else:
            score = d
        i = score.argmin()
        if d[i] > radius:
            return None
        return faces[i], coeff[i], float(d[i]), bones

    def pins(self, gid, path, anchor, distinct=False):
        # Wide cards can span many faces. Match each root separately.
        face, bary, _, bones = anchor
        target = .75 * path[:, 0] + .25 * path[:, 1]
        radius = .9 * self.scale
        ok = self.visible(gid)
        ok &= ((self.lower <= target.max(0)+radius) & (self.upper >= target.min(0)-radius)).all(axis=1)
        ids = np.unique(self.faces[ok])
        if bones is not None:
            overlap = (np.isin(self.joints[ids], bones)*self.weights[ids]).sum(axis=1)
            ids = ids[overlap >= .12]
        if not len(ids):
            ids = face
        dist = np.linalg.norm(target[:, None]-self.pos[ids], axis=2)
        pins = ids[dist.argmin(axis=1)]
        far = dist.min(axis=1) > radius
        fallback = face[bary.argmax()]
        prefer = far & (np.linalg.norm(target-self.pos[fallback], axis=1) < dist.min(axis=1))
        pins[prefer] = fallback
        if distinct:
            # Adjacent base vertices cannot share a pin: their triangle
            # would collapse. UV seams can duplicate a support position.
            used = set()
            for row in np.argsort(dist.min(axis=1)):
                for col in np.argsort(dist[row]):
                    key = tuple(self.pos[ids[col]])
                    if key not in used:
                        pins[row] = ids[col]
                        used.add(key)
                        break
        return pins


def _sample_card(tri, uv, samples):
    """Map strand samples to UV triangles, clamping at an irregular outline."""
    a, b, c = uv[tri].transpose(1, 0, 2)
    det = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1]) - (b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
    det = np.where(abs(det)<1e-10, np.inf, det)
    x, y = (samples[:, None] - a).transpose(2, 0, 1)
    s = (x*(c[:, 1]-a[:, 1])-y*(c[:, 0]-a[:, 0]))/det
    t = (y*(b[:, 0]-a[:, 0])-x*(b[:, 1]-a[:, 1]))/det
    bary = np.stack([1-s-t, s, t], axis=-1)
    score = bary.min(axis=2)
    score[:, ~np.isfinite(det)] = -np.inf
    k = score.argmax(axis=1)
    coeff = bary[np.arange(len(k)), k].clip(0, 1)
    return tri[k], coeff/coeff.sum(axis=1, keepdims=True)


def _wing_guide(support, path, progress, rng):
    """Follow the adjacent permanent wing, retaining the source fan at the tips."""
    count = len(path)
    faces = support.wing
    surface = support.pos[faces]
    guide = []
    for center in path.mean(axis=0):
        bary, dist = _closest(center, surface)
        i = dist.argmin()
        guide.append((faces[i], bary[i]))
    ids = np.stack([g[0] for g in guide])
    weights = np.stack([g[1] for g in guide])
    curve = (support.pos[ids]*weights[..., None]).sum(axis=1)
    # Blend along the wing gradually, avoiding a kink at the first segment.
    follow = rng.uniform(.52, .94, (count, 1)) * (1 - .15*progress**2)
    follow *= np.sin(np.minimum(1, progress*2.5)*np.pi/2)
    path += (curve-path) * follow[..., None]
    return np.tile(ids, (count, 1)), np.tile(weights, (count, 1)), follow.reshape(-1, 1)


FANS = 8


def fibre_atlas():
    """Curves in lock-local UVs, with a soft footprint and staggered tips."""
    rng = np.random.default_rng(71)
    y, x = np.mgrid[0:256, 0:128].astype(np.float32)
    x, y = (x+.5)/128, (y+.5)/256
    lanes = []
    for _ in range(FANS):
        alpha = np.zeros_like(x)
        for u in np.linspace(-.35, .35, 6):
            end = rng.uniform(.64, 1.)
            v = y/end
            center = .5 + u*(.68+.38*y) + rng.uniform(-.05, .05)*v
            center += rng.uniform(-.055, .055)*np.sin(v*np.pi)
            radius = rng.uniform(.018, .037)*np.clip(1-v**3, .15, 1)
            coverage = np.exp(-((x-center)/radius)**2)*np.clip((1-v)*6, 0, 1)
            alpha += (1-alpha)*coverage
        lanes.append(alpha)
    result = np.full((256, 128*FANS, 4), 255, np.uint8)
    result[..., 3] = np.rint(255*np.concatenate(lanes, axis=1))
    return result


def _fade_folded_rims(coat, triangles):
    """A transverse fold can expose a hard edge in the middle of a card."""
    a, b, c = coat["POSITION"][triangles].transpose(1, 0, 2)
    normals = _unit(np.cross(b-a, c-a))
    edges = {}
    for face, (i, j, k) in enumerate(triangles):
        for s, t in ((i, j), (j, k), (k, i)):
            edges.setdefault((min(s, t), max(s, t)), []).append(face)
    local = coat["TEXCOORD_1"]
    rim = set()
    for (s, t), faces in edges.items():
        if len(faces) != 2 or normals[faces[0]] @ normals[faces[1]] >= -.4:
            continue
        (u, v), (x, y) = local[s], local[t]
        # Avoid roots, longitudinal seams, hidden cards and already faded tips.
        if (abs(u-x) > .22 and min(v, y) > .30 and (v+y)*.5 < .91
                and coat["COLOR_0"][s, 3] > 0):
            rim.update((s, t))
    if rim:
        ids = list(rim)
        local[ids, 1] = np.maximum(local[ids, 1], .94)


def strands(support, gid, start, p, uv, normals, indices, shell):
    """Return one aggregate of tapered locks per original primitive."""
    rng = np.random.default_rng(start)
    parts = []
    attachment = np.array([1., .58, .19, 0., 0., 0.])
    attachment = np.interp(np.linspace(0, 5, LOCK_STEPS), np.arange(6), attachment)
    steps = len(attachment)
    progress = np.linspace(0, 1, steps, dtype=np.float32)
    carrier = {"POSITION": p.copy(), "COLOR_0": np.ones((len(p), 4), np.float32),
               "TEXCOORD_1": np.zeros((len(p), 2), np.float32)}
    source = np.arange(start, start+len(p))
    pins = source.copy()
    influence = np.zeros(len(p), np.float32)
    guides = np.repeat(source[:, None], 3, axis=1)
    guide_mix = np.zeros((len(p), 3), np.float32)
    drape_delta = np.zeros_like(p)
    bends = []
    for tri in _components(indices.reshape(-1, 3), len(p)):
        ids = np.unique(tri)
        lo, hi = uv[ids].min(0), uv[ids].max(0)
        span = hi-lo
        if span.min() < 1e-5:
            continue
        ends = []
        for end in (hi[1], lo[1]):
            edge = ids[abs(uv[ids, 1]-end) < .15*span[1]]
            bones = None
            if support.joints is not None:
                bones = np.unique(support.joints[start+edge][support.weights[start+edge] > .05])
            ends.append(support.anchor(p[edge].mean(0), gid, bones))
        # Prefer the atlas convention when both ends touch the body.
        high, low = ends
        reverse = low is not None and (high is None or low[2]+.08*support.scale < high[2])
        anchor = low if reverse else high
        v0, v1 = (lo[1], hi[1]) if reverse else (hi[1], lo[1])
        # The matching fringe is an island in a larger primitive on the
        # opposite wing. Identify the leading edge on either side in bind space.
        center = p[ids].mean(axis=0)
        fringe = (gid in (10, 110, 210) and support.wing is not None and
                  len(ids) == 12 and abs(center[0]) > 8*support.scale and
                  center[2] > 0 and hi[0] < .30 and hi[1] < .50)
        count = 80 if fringe else 32
        along = np.clip((uv[ids, 1]-v0)/(v1-v0), 0, 1)
        carrier["COLOR_0"][ids, 3] = 0 if fringe else 1-.12*along**3
        carrier["TEXCOORD_1"][ids] = np.column_stack(((uv[ids, 0]-lo[0])/span[0], along))
        # Inner rear fringe: a side column bridges the tail gap when the
        # wing folds. Ease the first free row along its own UV column.
        bend = None
        if (gid in (110, 210) and anchor is not None and len(ids) == 8
                and center[2] < -4*support.scale and abs(center[0]) < 3*support.scale
                and hi[0] < .30 and hi[1] < .50):
            inner = ids[abs(p[ids, 0]).argmin()]
            col = ids[abs(uv[ids, 0]-uv[inner, 0]) < .05*span[0]]
            if len(col) == 4:
                rows = col[np.argsort(carrier["TEXCOORD_1"][col, 1])]
                a, b, c = rows[:3]
                v = carrier["TEXCOORD_1"][rows, 1]
                if v[0] < .06 and .2 < v[1] < .45 and .55 < v[2] < .8:
                    bend = (a, b, c)
        # Follow the actual UV surface, independent of RE tangent handedness.
        t = progress[None, :] * rng.uniform(.48, .91, (count, 1))
        if not fringe:
            # Extend only the free section. The first two samples also
            # determine the support vertex and must stay fixed.
            t += (.405*progress[None, :]-.35*t)*np.clip((progress-progress[1])*3, 0, 1)
        u = (np.arange(count)[:, None] + rng.random((count, 1))) / count
        u = u + rng.uniform(-.09, .09, (count, 1))*t
        samples = np.stack([lo[0]+span[0]*u.clip(.04, .96), v0+(v1-v0)*t], axis=-1)
        vi, co = _sample_card(tri, uv, samples.reshape(-1, 2))

        def interpolate(values):
            return (values[vi]*co[:, :, None]).sum(axis=1).reshape(count, steps, -1)

        path = interpolate(p)
        normal = _unit(interpolate(normals))
        guide = _wing_guide(support, path, progress, rng) if fringe else None
        if anchor is not None:
            # A blended skin at a barycentric point drifts as the face bends.
            # Pin each root to the nearest corner with the identical skin.
            corners = support.pins(gid, path, anchor)
            if not fringe:
                # Bind the visible undercoat as well as the fine locks. Match
                # the root at each column, easing out before the free end.
                columns = np.abs(uv[ids, None, 0]-samples[None, :, 0, 0]).argmin(axis=1)
                targets = corners[columns].copy()
                roots = along < .06
                targets[roots] = support.pins(gid, np.repeat(p[ids[roots], None], 2, axis=1),
                                             anchor, distinct=True)
                root = path[columns, 0]
                delta = support.pos[targets]-root
                weight = np.maximum(0, 1-along/.72)**2
                weight[roots] = 1
                carrier["POSITION"][ids] += delta*weight[:, None]
                pins[ids], influence[ids] = targets, weight
                # A root pin alone leaves a rigid free edge hanging below
                # the folded wing. Ease excess distance back to the surface.
                fit = None
                free = ids[~roots]
                if len(free):
                    current = carrier["POSITION"][free]
                    fit = support.drape(gid, current, anchor[3])
                    if fit is not None:
                        face, bary = fit
                        surface = (support.pos[face]*bary[..., None]).sum(axis=1)
                        gap = np.linalg.norm(current-surface, axis=1)/support.scale
                        clearance = .36 - .14*np.clip((gap-.55)/.65, 0, 1)
                        # The narrow rear wing fringes fold against the membrane.
                        # Keep their shorter profile in both break states.
                        if gid in (110, 210):
                            clearance *= .38
                        fraction = .96*np.maximum(0, 1-clearance/np.maximum(gap, 1e-6))
                        drape_delta[free] = (surface-current)*fraction[:, None]
                        carrier["POSITION"][free] += drape_delta[free]
                        rim_positions = carrier["POSITION"][ids].copy() if gid in (105, 205) else None
                        guides[free] = face
                        guide_mix[free] = bary*fraction[:, None]
                        # Paired inner trailing-edge cards can sink beneath
                        # the wing on folding. Keep roots and tips fixed and
                        # feed the same mid-row clearance to the fine locks.
                        if (gid == 105 and len(ids) == 11
                                and 3.1*support.scale < abs(center[0]) < 4.1*support.scale
                                and -6.3*support.scale < center[2] < -5.6*support.scale):
                            mid = ids[(along > .20) & (along < .80)]
                            lift = normals[mid] * (.03 * support.scale)
                            carrier["POSITION"][mid] += lift
                            drape_delta[mid] += lift
                        path += interpolate(drape_delta)
                if bend is not None:
                    a, b, c = bend
                    xyz = carrier["POSITION"]
                    correction = .75*((xyz[a]+xyz[c])*.5-xyz[b])
                    xyz[b] += correction
                    path += ((vi == b)*co).sum(axis=1).reshape(count, steps, 1)*correction
                    bends.append(bend)
                if gid in (105, 205):
                    # Fitting can compress the last rows onto the wing rim.
                    # Measure progress along the fitted card, including folds
                    # whose visible silhouette falls before the final UV row.
                    # Measure fade on the original silhouette before the local lift.
                    fitted = rim_positions if fit is not None else carrier["POSITION"][ids].copy()
                    fitted[roots] = support.pos[targets[roots]]
                    origin = fitted[roots].mean(axis=0)
                    reach = (fitted-origin) @ _unit(fitted[along > .94].mean(axis=0)-origin)
                    if reach.max() > .1*support.scale:
                        carrier["TEXCOORD_1"][free, 1] = np.maximum(along[~roots], reach[~roots]/reach.max())
            # Ease the correction into the first half of the lock, keeping
            # the original tip and avoiding a sharp kink after the pin.
            shift = support.pos[corners] - path[:, 0]
            path += shift[:, None] * attachment[None, :, None]
        tangent = _unit(np.gradient(path, axis=1))
        axis = _unit(np.cross(normal, tangent))
        flow = shell["flow"]
        x, y = ((samples % 1)*flow.shape[1::-1]).astype(int).transpose(2, 0, 1)
        f = flow[y, x, :3].astype(np.float32)/255
        lean = (f[..., :2]*2-1) * shell["strength"]
        lift = (normal + lean[..., :1]*axis + lean[..., 1:]*tangent)
        height = rng.uniform(.012, .105, (count, 1)) * np.sin(progress * 2.25)
        if not fringe:
            height *= 1.85
        path += lift * (f[..., 2]*height*support.scale)[..., None]
        grain = shell["grain"]
        gx, gy = ((samples[:, 2] % 1)*grain.shape[::-1]).astype(int).T
        density = grain[gy, gx, None]/255
        # The centreline follows the existing skin. Spread the fan across
        # the silhouette instead of emitting rigid spikes from its middle.
        twist = np.sin(np.arange(count)[:, None, None]*2.4)*.75
        across = _unit(axis + twist*normal)
        width = (.058+.043*density)*support.scale*(1-.45*progress)
        if fringe:
            width *= .45
        width[:, 0] = .002*support.scale
        edge = across*width[..., None]
        points = np.stack([path-edge, path+edge], axis=2).reshape(-1, 3)
        tex = np.empty((count, steps, 2, 2), np.float32)
        tex[..., 0] = ((np.arange(count)[:, None, None] % FANS) + np.array([.01, .99]))/FANS
        tex[..., 1] = progress[:, None]
        color = np.ones((count, steps, 2, 4), np.float32)
        color[..., :3] *= (.65+.35*density)[:, :, None, None]
        color[..., 3] = ((.48+.28*density)*(1-progress**5)*(.45+.55*progress))[..., None]
        attrs = {"POSITION": points, "NORMAL": np.repeat(normal.reshape(-1, 3), 2, axis=0),
                 "TEXCOORD_0": tex.reshape(-1, 2), "COLOR_0": color.reshape(-1, 4)}
        if support.joints is not None:
            if bend is not None:
                # Carry the same correction into the lock skinning weights.
                a, b, c = bend
                share = ((vi == b)*co).sum(axis=1)*.375
                co = np.column_stack((np.where(vi == b, co*.25, co), share, share))
                vi = np.column_stack((vi, np.tile([a, c], (len(vi), 1))))
            if not fringe and np.any(guide_mix[ids]):
                # Interpolate exactly the same support contribution as the
                # card, so fine locks do not remain behind in mid-air.
                mix = guide_mix[vi]
                extra = (co[..., None]*mix).reshape(len(co), -1)
                co = np.column_stack((co*(1-mix.sum(axis=2)), extra))
                vi = np.column_stack((vi+start, guides[vi].reshape(len(vi), -1)))
            else:
                vi = vi + start
            if guide is not None:
                guide_ids, guide_weights, follow = guide
                vi = np.column_stack([vi, guide_ids])
                co = np.column_stack([co*(1-follow), guide_weights*follow])
            if anchor is not None:
                blend = np.tile(attachment, count)[:, None]
                vi = np.column_stack([vi, np.repeat(corners, steps)])
                co = np.column_stack([co*(1-blend), blend])
            joints, weights = _skin(vi, co, support.joints, support.weights)
            if anchor is not None:
                w = support.weights[corners]
                order = np.argsort(-w, axis=1)[:, :4]
                best = np.take_along_axis(w, order, axis=1)
                joints[::steps] = np.take_along_axis(support.joints[corners], order, axis=1)
                weights[::steps] = best / np.maximum(best.sum(axis=1, keepdims=True), 1e-6)
            attrs["JOINTS_0"] = np.repeat(joints, 2, axis=0)
            attrs["WEIGHTS_0"] = np.repeat(weights, 2, axis=0)
        parts.append((attrs, corners if anchor is not None else None, reverse, int(ids.min())))
    if not parts:
        return None
    merged = {k: np.concatenate([a[k] for a, *_ in parts]) for k in parts[0][0]}
    strip = np.arange(len(merged["POSITION"])).reshape(-1, steps, 2)
    idx = np.stack([strip[:, :-1, 0], strip[:, :-1, 1], strip[:, 1:, 0],
                    strip[:, 1:, 0], strip[:, :-1, 1], strip[:, 1:, 1]], axis=-1).ravel()
    fixed = influence == 1
    carrier["POSITION"][fixed] = support.pos[pins[fixed]]
    _fade_folded_rims(carrier, indices.reshape(-1, 3))
    if support.joints is not None:
        root_mix = np.column_stack((1-influence, influence))*(1-guide_mix.sum(axis=1, keepdims=True))
        carrier["JOINTS_0"], carrier["WEIGHTS_0"] = _skin(
            np.column_stack((source, pins, guides)), np.column_stack((root_mix, guide_mix)),
            support.joints, support.weights)
        # Match the support's top-four order even when bone weights tie.
        w = support.weights[pins[fixed]]
        order = np.argsort(-w, axis=1)[:, :4]
        best = np.take_along_axis(w, order, axis=1)
        carrier["JOINTS_0"][fixed] = np.take_along_axis(support.joints[pins[fixed]], order, axis=1)
        carrier["WEIGHTS_0"][fixed] = best / np.maximum(best.sum(axis=1, keepdims=True), 1e-6)
        if bends:
            rows = np.asarray(bends)
            mix = np.tile([.375, .25, .375], (len(rows), 1))
            j, w = _skin(rows, mix, carrier["JOINTS_0"], carrier["WEIGHTS_0"])
            carrier["JOINTS_0"][rows[:, 1]] = j
            carrier["WEIGHTS_0"][rows[:, 1]] = w
    return merged, idx, parts, carrier
