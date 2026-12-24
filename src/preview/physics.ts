import type * as THREE from 'three'
import { ChainPhysics, type ChainSpec } from './chain-physics'
import { SpringBoneSystem, type SpringSpec } from './spring-bone'

export interface PetPhysics {
  readonly solver: 'chain2' | 'spring'
  readonly count: number
  readonly physicalCount: number
  readonly maxSwingDeg: number
  readonly strengthValue: number
  /** 关节间穿插诊断，不是身体碰撞修正次数。 */
  readonly collisionReport: number
  readonly bodyClampedCount: number
  groundEnabled: boolean
  bodyCollisionEnabled: boolean
  setStrength(value: number): void
  setAnimatedNames(names: Iterable<string>, previewRotations?: ReadonlyMap<string, THREE.Quaternion>,
    followPreviewRoots?: boolean, followFur?: boolean): void
  captureAnimatedStartup(): void
  reset(): void
  update(dt: number, paused?: boolean, previewSecondaryMotion?: boolean): void
  dispose(): void
}

/** 旧版 chain2 产物没有 format；只有全部分段具备明确游戏力参数时识别。 */
export function physicsFormat(spec: SpringSpec): 'chain2' | 'spring' {
  if (spec.format === 'chain2' || spec.format === 'spring') return spec.format
  if (spec.format != null) throw new Error(`Unsupported spring format: ${spec.format}`)
  const segments = spec.chains.flatMap(c => c.segments ?? [])
  const chain2 = segments.length > 0 && segments.every(s => {
    const value = s as unknown as Record<string, unknown>
    return ['gravityY', 'springForce', 'damping'].every(k =>
      typeof value[k] === 'number' && Number.isFinite(value[k]))
  })
  return chain2 ? 'chain2' : 'spring'
}

/** 两个入口必须调用同一工厂；不按应用名称选择不同积分器。 */
export function createPetPhysics(root: THREE.Object3D, spec: SpringSpec): PetPhysics {
  const solver = physicsFormat(spec)
  const legacy = solver === 'spring' ? new SpringBoneSystem(root, spec) : null
  const chain = solver === 'chain2'
    ? new ChainPhysics(root, spec as unknown as { chains: ChainSpec[] }) : null
  // 复用已有身体胶囊约束；此对象只调用碰撞通道，绝不调用 update/动画跟随。
  const constraints = chain && spec.bodyColliders?.length
    ? new SpringBoneSystem(root, spec) : null
  let ground = solver === 'spring'
  let body = true
  let strength = 1
  let disposed = false
  const chainBones = new Set(spec.chains.flatMap(c => c.segments?.map(s => s.bone) ?? [c.node]))
  let constraintBones = chainBones
  const system = chain ?? legacy!
  if (chain) chain.groundEnabled = ground
  return {
    solver,
    get count() { return system.count },
    get physicalCount() { return chain ? chain.physicalCount2 : legacy!.physicalCount },
    get maxSwingDeg() {
      return Math.max(0, ...system.debugState().map(j => j.swingDeg))
    },
    get strengthValue() { return strength },
    get collisionReport() { return chain?.collisionReport ?? 0 },
    get bodyClampedCount() { return (constraints ?? legacy)?.bodyClampedCount ?? 0 },
    get groundEnabled() { return ground },
    set groundEnabled(value: boolean) {
      ground = value
      if (chain) chain.groundEnabled = value
      else legacy!.setGroundCollision(value)
    },
    get bodyCollisionEnabled() { return body },
    set bodyCollisionEnabled(value: boolean) {
      body = value
      if (legacy) legacy.bodyCollisionEnabled = value
    },
    setStrength(value) {
      strength = Math.max(0, Math.min(1.5, value))
      system.setStrength(strength)
    },
    setAnimatedNames(names, previewRotations, followPreviewRoots, followFur) {
      const animated = new Set(names)
      if (chain) chain.setAnimatedNames(animated, previewRotations, followPreviewRoots, followFur)
      else legacy!.setAnimatedNames(animated)
      constraintBones = new Set([...chainBones].filter(name => !animated.has(name)))
    },
    captureAnimatedStartup() { if (!disposed) legacy?.captureAnimatedStartup() },
    reset() { system.reset() },
    update(dt, paused = false, previewSecondaryMotion = false) {
      if (disposed || paused || !(dt > 0)) return
      if (chain) chain.update(dt, previewSecondaryMotion)
      else legacy!.update(dt)
      if (body && strength > 1e-4) constraints?.applyBodyConstraints(constraintBones)
    },
    dispose() {
      disposed = true
      system.dispose()
      constraints?.dispose()
    },
  }
}
