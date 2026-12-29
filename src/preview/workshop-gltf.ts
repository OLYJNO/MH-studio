import type { BufferGeometry, Material, Object3D, Skeleton, Texture } from 'three'
import type { GLTF } from 'three/examples/jsm/loaders/GLTFLoader.js'

function resourcesOf(model: GLTF | null, environment: Texture | null = null) {
  const geometries = new Set<BufferGeometry>()
  const materials = new Set<Material>()
  const textures = new Set<Texture>()
  const skeletons = new Set<Skeleton>()
  const bitmaps = new Set<ImageBitmap>()
  const textureOf = (value: unknown): void => {
    const texture = value as Texture | undefined
    // A model may borrow the viewer’s PMREM texture for local reflections.
    if (!texture?.isTexture || texture === environment) return
    textures.add(texture)
    const data = texture.source.data as unknown
    for (const image of Array.isArray(data) ? data : [data]) {
      if (typeof ImageBitmap !== 'undefined' && image instanceof ImageBitmap) bitmaps.add(image)
    }
  }
  for (const root of new Set(model ? [model.scene, ...model.scenes] : [])) {
    root.traverse(node => {
      const mesh = node as Object3D & { geometry?: BufferGeometry; material?: Material | Material[]; skeleton?: Skeleton }
      if (mesh.geometry) geometries.add(mesh.geometry)
      if (mesh.skeleton) skeletons.add(mesh.skeleton)
      for (const material of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
        if (!material || materials.has(material)) continue
        materials.add(material)
        for (const value of Object.values(material)) textureOf(value)
      }
    })
  }
  return { geometries, materials, textures, skeletons, bitmaps }
}

/** Release resources owned by a parsed workshop GLB, including its unused scenes. */
export function releaseWorkshopGltf(
  model: GLTF, retained: GLTF | null = null, environment: Texture | null = null,
): void {
  if (model === retained) return
  const owned = resourcesOf(model, environment)
  const live = resourcesOf(retained)
  for (const geometry of owned.geometries) if (!live.geometries.has(geometry)) geometry.dispose()
  for (const material of owned.materials) if (!live.materials.has(material)) material.dispose()
  const liveBoneTextures = new Set<Texture | null>([...live.skeletons].map(skeleton => skeleton.boneTexture))
  for (const skeleton of owned.skeletons) {
    if (live.skeletons.has(skeleton)) continue
    if (skeleton.boneTexture) {
      owned.textures.add(skeleton.boneTexture)
      skeleton.boneTexture = null
    }
    skeleton.dispose()
  }
  for (const texture of owned.textures) {
    if (!live.textures.has(texture) && !liveBoneTextures.has(texture)) texture.dispose()
  }
  for (const image of owned.bitmaps) if (!live.bitmaps.has(image)) image.close()
}
