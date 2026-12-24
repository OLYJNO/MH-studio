import { MathUtils, Quaternion, Vector3, type AnimationClip, type Object3D } from 'three'
import type { SpringSpec } from './spring-bone'

interface FinJoint {
  bone: Object3D
  base: Quaternion
}

interface HeadFin {
  bend: FinJoint
  tip: FinJoint
  end: Object3D
  anchor: Object3D
  ancestors: Object3D[]
  previous: Quaternion
  swing: Vector3
  initialized: boolean
  applied: boolean
}

const END_NAME = /^[LR]_Head_Fin[12]_CH_end$/
const STEM_NAME = /^[LR]_Head_Fin[12]_00$/
const MAX_ANGLE = MathUtils.degToRad(15)
const LAG_SECONDS = 0.42

/** Workshop inertia for the four known, skinned head fins. */
export class HeadFinPreview {
  private readonly fins: HeadFin[] = []
  private active: HeadFin[] = []
  private readonly rotation = new Quaternion()
  private readonly delta = new Quaternion()
  private readonly offset = new Quaternion()
  private readonly inverseParent = new Quaternion()
  private readonly angularVelocity = new Vector3()
  private readonly direction = new Vector3()
  private readonly axis = new Vector3()
  private readonly pivot = new Vector3()
  maxAngleDeg = 0

  constructor(root: Object3D, spec: SpringSpec | null) {
    // The animation-only variant has the same skeleton and no spring extras.
    // When extras exist, restrict this overlay to fins listed in the model.
    const ends = spec
      ? spec.chains.map(chain => root.getObjectByName(chain.node))
      : ['L', 'R'].flatMap(side => ['1', '2'].map(fin => root.getObjectByName(`${side}_Head_Fin${fin}_CH_end`)))
    const uniqueEnds = new Set(ends.filter((end): end is Object3D => !!end && END_NAME.test(end.name)))
    for (const end of uniqueEnds) {
      const prefix = end.name.slice(0, -'_CH_end'.length)
      const isFirst = prefix.endsWith('1')
      const tip = end.parent, bend = tip?.parent, anchor = bend?.parent
      if (!tip || !bend || !anchor || tip.name !== `${prefix}_0${isFirst ? 3 : 2}`
        || bend.name !== `${prefix}_0${isFirst ? 2 : 1}`) continue
      const ancestors = []
      let bone: Object3D | null = anchor
      while (bone?.name.startsWith(prefix.slice(0, -1))) {
        ancestors.push(bone)
        bone = bone.parent
      }
      if (!ancestors.some(joint => STEM_NAME.test(joint.name)) || bone?.name !== 'Head') continue
      this.fins.push({ bend: { bone: bend, base: new Quaternion() }, tip: { bone: tip, base: new Quaternion() },
        end, anchor, ancestors, previous: new Quaternion(), swing: new Vector3(), initialized: false, applied: false })
    }
  }

  get count(): number { return this.active.length }
  get available(): number { return this.fins.length }

  selectClip(clip: AnimationClip): void {
    this.reset()
    if (!(clip.duration > 0)) {
      this.active = []
      return
    }
    const keyed = new Set(clip.tracks.filter(track => track.times.length > 1).map(track => track.name))
    this.active = this.fins.filter(fin =>
      ![fin.bend.bone, fin.tip.bone, ...fin.ancestors].some(bone =>
        keyed.has(`${bone.name}.quaternion`)))
  }

  /** Restore what the animation mixer wrote, including unchanged single keys. */
  restorePose(): void {
    for (const fin of this.active) {
      if (!fin.applied) continue
      fin.bend.bone.quaternion.copy(fin.bend.base)
      fin.tip.bone.quaternion.copy(fin.tip.base)
      fin.applied = false
    }
  }

  reset(): void {
    this.restorePose()
    this.maxAngleDeg = 0
    for (const fin of this.active) {
      fin.swing.set(0, 0, 0)
      fin.initialized = false
    }
  }

  update(dt: number, strength: number): void {
    if (!(dt > 0) || !this.active.length) return
    if (!(strength > 0)) { this.reset(); return }
    const response = -Math.expm1(-11 * Math.min(dt, 1 / 15))
    this.maxAngleDeg = 0
    for (const fin of this.active) {
      fin.anchor.getWorldQuaternion(this.rotation)
      if (!fin.initialized) {
        fin.previous.copy(this.rotation)
        fin.initialized = true
        continue
      }
      this.delta.copy(fin.previous).invert().premultiply(this.rotation).normalize()
      fin.previous.copy(this.rotation)
      this.angularVelocity.set(this.delta.x, this.delta.y, this.delta.z)
      const sin = this.angularVelocity.length()
      const radians = 2 * Math.atan2(sin, Math.abs(this.delta.w))
      this.angularVelocity.multiplyScalar(sin > 1e-7
        ? -Math.sign(this.delta.w || 1) * radians * LAG_SECONDS * strength / (sin * dt)
        : 0)

      // Remove twist around the fin's long axis. Both bones bend about the
      // same world-space direction, distributing the angular lag along the fin.
      fin.end.getWorldPosition(this.direction).sub(fin.bend.bone.getWorldPosition(this.pivot)).normalize()
      this.angularVelocity.addScaledVector(this.direction, -this.angularVelocity.dot(this.direction))
      fin.swing.lerp(this.angularVelocity.clampLength(0, MAX_ANGLE), response)
      const angle = fin.swing.length()
      this.axis.copy(fin.swing).normalize()
      this.bendJoint(fin.bend, angle * 0.44)
      this.bendJoint(fin.tip, angle * 0.56)
      fin.applied = true
      this.maxAngleDeg = Math.max(this.maxAngleDeg, MathUtils.radToDeg(angle))
    }
  }

  private bendJoint(joint: FinJoint, angle: number): void {
    const parent = joint.bone.parent!
    parent.getWorldQuaternion(this.inverseParent).invert()
    this.direction.copy(this.axis).applyQuaternion(this.inverseParent)
    joint.base.copy(joint.bone.quaternion)
    joint.bone.quaternion.premultiply(this.offset.setFromAxisAngle(this.direction, angle))
  }
}
