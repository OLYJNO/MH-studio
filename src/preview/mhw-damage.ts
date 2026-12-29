import type { Object3D, SkinnedMesh } from 'three'

// Old exports lack damageSurface. Only use known MHW material names there.
function isSurface(mesh: SkinnedMesh): boolean {
  const d = mesh.userData
  if (!d.breakPart || Array.isArray(mesh.material)) return false
  return d.damageSurface ?? /^Ch_EM(?:050_Mt__7$|018_Mt__7kizu$|024_Mt__damage$|013_damage_Mt__4$)/i.test(mesh.material.name)
}

// Intern positions and effective skin influences. Different UVs are expected.
function vertexIds(mesh: SkinnedMesh, ids: Map<string, number>, xs: Set<number>, insert: boolean) {
  const { position: p, skinIndex: joints, skinWeight: weights } = mesh.geometry.attributes
  const result = new Int32Array(p.count)
  for (let i = 0; i < p.count; i++) {
    if (insert) xs.add(p.getX(i))
    else if (!xs.has(p.getX(i))) continue
    const skin = []
    for (let j = 0; j < 4; j++) {
      const w = weights.getComponent(i, j)
      if (w) skin.push(joints.getComponent(i, j) + ':' + w)
    }
    const key = [p.getX(i), p.getY(i), p.getZ(i), ...skin.sort()].join(',')
    if (insert && !ids.has(key)) ids.set(key, ids.size + 1)
    result[i] = ids.get(key) ?? 0
  }
  return result
}

function faces(mesh: SkinnedMesh, ids: Int32Array, visit: (key: string) => void) {
  const index = mesh.geometry.index!
  for (let i = 0; i < index.count; i += 3) {
    const a = ids[index.getX(i)], b = ids[index.getX(i + 1)], c = ids[index.getX(i + 2)]
    if (!a || !b || !c || a === b || b === c || c === a) continue
    // Cyclic rotations only. Opposite winding may be an intentional inner face.
    visit((a < b && a < c ? [a, b, c] : b < c ? [b, c, a] : [c, a, b]).join(','))
  }
}

export function prioritizeDamageSurfaces(root: Object3D) {
  const parts: SkinnedMesh[] = []
  root.traverse(obj => {
    const m = obj as SkinnedMesh
    if (!m.isSkinnedMesh || !Number.isInteger(m.userData.sourcePart) ||
        m.userData.pet !== 'part' || !m.geometry.index || m.morphTargetInfluences ||
        Array.isArray(m.material) ||
        ((m.material.transparent || !m.material.depthWrite) &&
          !(m.userData.damageSurface === true && m.material.transparent && isSurface(m))) ||
        !m.material.depthTest || !m.geometry.attributes.skinIndex || !m.geometry.attributes.skinWeight) return
    parts.push(m)
  })
  const overlays = parts.filter(isSurface)
  if (!overlays.length) return
  const ids = new Map<string, number>()
  const xs = new Set<number>()
  const matched = new Set<SkinnedMesh>()
  const lookup = new Map<string, SkinnedMesh[]>()
  for (const layer of overlays) {
    faces(layer, vertexIds(layer, ids, xs, true), key => {
      const list = lookup.get(key) ?? []
      list.push(layer)
      lookup.set(key, list)
    })
  }
  for (const base of parts) {
    if (isSurface(base)) continue
    const group = base.userData.visibleCondition
    if (group !== 0 && group !== 1 && !base.userData.breakPart) continue
    faces(base, vertexIds(base, ids, xs, false), key => {
      for (const layer of lookup.get(key) ?? []) {
        if (group !== 0 && group !== 1 && group !== layer.userData.visibleCondition) continue
        if (base.parent !== layer.parent || base.skeleton !== layer.skeleton ||
            !base.bindMatrix.equals(layer.bindMatrix) || !base.matrix.equals(layer.matrix)) continue
        // Draw later with the standard LessEqual depth test. Keep the substrate
        // for masked pixels and when switching back to the intact state.
        layer.renderOrder = Math.max(layer.renderOrder, base.renderOrder + 1)
        matched.add(layer)
      }
    })
  }
  // One depth unit compensates for rounding differences across UV seams.
  // Don't change a material shared with intact meshes or unrelated parts.
  if (!matched.size) return
  const shared = new Set()
  root.traverse(obj => {
    const m = obj as SkinnedMesh
    if (!m.isMesh || matched.has(m)) return
    for (const mat of Array.isArray(m.material) ? m.material : [m.material]) shared.add(mat)
  })
  for (const layer of matched) {
    if (Array.isArray(layer.material) || layer.material.polygonOffset) continue
    if (shared.has(layer.material)) layer.material = layer.material.clone()
    layer.material.polygonOffset = true
    layer.material.polygonOffsetFactor = 0
    layer.material.polygonOffsetUnits = -1
  }
}
