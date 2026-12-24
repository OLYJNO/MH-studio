import * as THREE from 'three'

/**
 * 弹簧骨骼（MHW `.spn2` 的运行时模拟）。
 *
 * glTF 没有物理，转换时把 spn2 的参数写进 `scenes[0].extras.spring`，
 * 这里按节点名找到骨骼，在 `mixer.update()` **之后**接管这些骨骼：
 *
 * 1. **有动画的链骨**：一阶低通「延迟跟随」。动画每帧写入局部四元数，我们让它
 *    慢慢靠过去（刚度越低滞后越久）—— 这是尾巴/翅膀甩动的主要来源。
 * 2. **没有动画的链骨**：真·次级动力学。MHW 的尾尖 4 节（B147~B150）在 lmt 里
 *    **没有任何关键帧**，靠物理甩动。只做延迟跟随的话它们会一直停在绑定姿势，
 *    尾巴就是一根僵直的棍子 —— 这是「尾巴僵硬/卡顿」的真因。
 *    做法：把父骨这一帧的转角当冲量喂给角速度（惯性滞后），叠加回弹刚度与阻尼，
 *    积分出 swing 偏移，再 `rest * swing` 写回。
 *
 * 全部用四元数增量的形式，并对 swing 角度和角速度**硬限幅**：宁可动作小一点，
 * 也绝不允许数值发散把尾巴甩穿身体。
 */

export interface SpringSegmentSpec {
  bone: string
  axis?: [number, number, number] | null
  limit?: number
  stiffness?: number
  damping?: number
  gravity?: number
  /** chain2 的 collisionRadius：该节毛发的粗细（米），地面约束用 */
  radius?: number
  /** 绑定姿势下「本骨主导顶点相对骨骼的世界 Y 最大下探」（米）。
   *  毛发网格比骨骼低 1m+，只约束骨骼本身不够；地面碰撞要求 骨骼位置 ≥ groundY + drop */
  drop?: number
  /** 0=球 1=胶囊（chain2 collisionShape） */
  shape?: number
}

export interface SpringChainSpec {
  node: string
  stiffness: number
  damping: number
  gravity: number
  /** 摆动轴（chain2 的 angleLimitDirection 四元数转成轴），父骨局部空间 */
  axis?: [number, number, number]
  /** 最大摆动角度（弧度，chain2 的 angleLimitRad） */
  limit?: number
  /**
   * 逐节参数：chain2 每条链有 nodeCount 节，**每一节都有自己的轴和角度限制**。
   * 有它时按节建关节（这才是游戏的实现）。
   */
  segments?: SpringSegmentSpec[]
  flag?: number
}

/** chain2 的 chainModelCollision：挂在某根骨骼上的球/胶囊碰撞体（米） */
export interface SpringBodyCollider {
  joint: string
  pairJoint?: string
  pos: [number, number, number]
  pairPos?: [number, number, number]
  radius: number
  endRadius?: number
  shape: number
}

export interface SpringSpec {
  /** 新产物显式标记格式；旧产物由共享工厂做兼容识别。 */
  format?: 'chain2' | 'spring'
  gravity: number
  chains: SpringChainSpec[]
  /** 地面高度（模型世界 Y；默认 0 = 模型脚底平面）。用于毛发/鳍/尾巴的地面碰撞 */
  groundY?: number
  /** chain2 的身体碰撞体（胶囊/球），用于毛发自穿插（第二阶段接入） */
  bodyColliders?: SpringBodyCollider[]
}

interface Joint {
  bone: THREE.Object3D
  /** spn2 原始刚度/阻尼（子孙关节继承同一组值） */
  rawStiff: number
  rawDamp: number
  flag: number
  /** 构造时的局部姿态 = 绑定姿势，物理骨以它为基准 */
  restQ: THREE.Quaternion
  /** 上一帧写回去的姿态（动画骨的一阶低通状态） */
  q: THREE.Quaternion
  /** 低通系数，越大跟得越紧（动画骨） */
  k: number
  /** 物理骨：相对 restQ 的附加旋转量（旋转向量的轴*角，弧度）与角速度（弧度/秒） */
  swingVec: THREE.Vector3
  vel: THREE.Vector3
  /** 二阶跟随：刚度（1/s²）、阻尼（1/s）、滞后时间常数（秒） */
  stiff: number
  damp: number
  lagSec: number
  /** 上一次父骨的局部旋转，用来算惯性冲量 */
  prevParent: THREE.Quaternion
  /** 受限摆动轴（chain2 的 angleLimitDirection）与最大角度 */
  swingAxis: THREE.Vector3
  swingLimit: number
  /** chain2 collisionRadius：毛发粗细，地面约束用（米） */
  radius: number
  /** 毛发网格相对骨骼的下探距离（米），地面约束用 */
  drop: number
  init: boolean
}

const MAX_DT = 1 / 30
/** 角速度上限（弧度/秒） */
const MAX_VEL = 8

/** 四元数对应的旋转角（弧度，取最短弧） */
function qAngle(q: THREE.Quaternion): number {
  const w = Math.min(1, Math.abs(q.w))
  return 2 * Math.acos(w)
}

const _dq = new THREE.Quaternion()
const _parentInv = new THREE.Quaternion()
const _step = new THREE.Quaternion()
const _axis = new THREE.Vector3()
const _axis2 = new THREE.Vector3()
const _target = new THREE.Vector3()
const _acc = new THREE.Vector3()
/** simulate() 里复用：父骨的世界旋转 */
const _pqWorld = new THREE.Quaternion()
/** 世界轴 → 父骨局部轴的转换用 */
const _pqWorldInv = new THREE.Quaternion()
/** 骨骼默认朝向（glTF/Blender 骨骼沿 +Y） */
const _boneUp = new THREE.Vector3(0, 1, 0)
/** 垂直于「限制锥轴」的摆动轴 */
const _perpAxis = new THREE.Vector3()
/** 锥轴转到父骨局部空间后的方向 */
const _coneLocal = new THREE.Vector3()
/** 备用参考轴（锥轴与 boneUp 平行时用） */
const _boneSide = new THREE.Vector3(0, 0, 1)
/** 地面碰撞复用缓存 */
const _gP = new THREE.Vector3()
const _gD = new THREE.Vector3()
const _gAxis = new THREE.Vector3()
const _gPp = new THREE.Vector3()
const _gWpp = new THREE.Quaternion()
const _gRc = new THREE.Quaternion()
const _gLocal = new THREE.Quaternion()
/** 身体碰撞复用缓存 */
const _bP = new THREE.Vector3()
const _bA = new THREE.Vector3()
const _bB = new THREE.Vector3()
const _bC = new THREE.Vector3()
const _bAB = new THREE.Vector3()
const _bOut = new THREE.Vector3()
const _bPp = new THREE.Vector3()
const _bV1 = new THREE.Vector3()
const _bV2 = new THREE.Vector3()
const _bAxis = new THREE.Vector3()
const _bRc = new THREE.Quaternion()
const _bWpp = new THREE.Quaternion()
const _bLocal = new THREE.Quaternion()

/** 从 GLB 的 scenes[0].extras.spring 取参数（也兼容 scene.userData） */
export function readSpringSpec(gltf: {
  parser?: { json?: { scenes?: { extras?: { spring?: SpringSpec } }[] } }
  scene?: THREE.Object3D
}): SpringSpec | null {
  const fromParser = gltf.parser?.json?.scenes?.[0]?.extras?.spring
  if (fromParser && fromParser.chains?.length) return fromParser
  const fromUserData = (gltf.scene?.userData as { spring?: SpringSpec } | undefined)?.spring
  if (fromUserData && fromUserData.chains?.length) return fromUserData
  return null
}

export class SpringBoneSystem {
  private joints: Joint[] = []
  /** 诊断：运行过程中见过的最大 swing 偏角（弧度）与最大父骨角速度 */
  maxSwingSeen = 0
  maxOmegaSeen = 0
  /** 有动画通道的骨骼名。不在集合里的链骨走物理 */
  private animated = new Set<string>()
  /** chain2 的身体碰撞体（胶囊），运行时每帧更新端点世界位置 */
  private colliders: {
    a: THREE.Object3D
    aPos: THREE.Vector3
    b: THREE.Object3D | null
    bPos: THREE.Vector3
    radius: number
    endRadius: number
  }[] = []

  /** 构造时记下的绑定姿态（懒创建的子孙关节也要用这一份，不能用播放中的姿态） */
  private restOf = new Map<string, THREE.Quaternion>()

  constructor(root: THREE.Object3D, spec: SpringSpec) {
    this.groundY = spec.groundY ?? 0
    const byName = new Map<string, THREE.Object3D>()
    root.traverse((o) => {
      if (o.name) {
        byName.set(o.name, o)
        this.restOf.set(o.name, o.quaternion.clone())
      }
    })
    for (const bc of spec.bodyColliders ?? []) {
      const a = byName.get(bc.joint)
      if (!a) continue
      const b = bc.pairJoint ? (byName.get(bc.pairJoint) ?? null) : null
      this.colliders.push({
        a,
        aPos: new THREE.Vector3(bc.pos?.[0] ?? 0, bc.pos?.[1] ?? 0, bc.pos?.[2] ?? 0),
        b,
        bPos: new THREE.Vector3(
          bc.pairPos?.[0] ?? 0, bc.pairPos?.[1] ?? 0, bc.pairPos?.[2] ?? 0),
        radius: Math.max(0, bc.radius ?? 0.1),
        endRadius: Math.max(0, bc.endRadius ?? bc.radius ?? 0.1),
      })
    }
    for (const c of spec.chains) {
      // 有 segments 就逐节建关节（游戏实现）；否则退回单节
      const segs: SpringSegmentSpec[] = c.segments && c.segments.length
        ? c.segments
        : [{ bone: c.node, axis: c.axis, limit: c.limit, stiffness: c.stiffness, damping: c.damping, gravity: c.gravity }]
      for (const sg of segs) {
        const bone = byName.get(sg.bone)
        if (!bone) continue
        this.joints.push(this.makeJoint(
          bone,
          sg.stiffness ?? c.stiffness,
          sg.damping ?? c.damping,
          c.flag ?? 0,
          sg.axis ?? undefined,
          sg.limit ?? c.limit,
          sg.radius ?? 0,
          sg.drop ?? 0,
        ))
      }
    }
  }

  private makeJoint(
    bone: THREE.Object3D, rawStiff: number, rawDamp: number, flag = 0,
    axis?: [number, number, number], limit?: number, radius = 0, drop = 0,
  ): Joint {
    // 兜底：旧版 physics2.py 导出的 spring spec 里没有 stiffness 字段（实际数据只有
    // damping/gravityY/springForce），直接算 rawStiff*0.5 会得到 NaN → 骨骼四元数全 NaN。
    const sVal = Number.isFinite(rawStiff) ? rawStiff : 0.55
    const dVal = Number.isFinite(rawDamp) ? rawDamp : 0.22
    // stiffness 90 -> k45（跟得紧），15 -> 7.5，10 -> 5（明显滞后）
    // tau = 1/k ≈ 0.02 / 0.13 / 0.2 s
    const k = Math.max(0.5, sVal * 0.5)
    return {
      bone,
      rawStiff: sVal,
      rawDamp: dVal,
      flag,
      restQ: (this.restOf.get(bone.name) ?? bone.quaternion).clone(),
      q: new THREE.Quaternion(),
      k,
      swingVec: new THREE.Vector3(),
      vel: new THREE.Vector3(),
      // 物理骨用 spec（chain2 的真实参数）换算，不再写死 26/9：
      // stiffness 0.41~1.2 → stiff 12~36（越大回弹越快、越硬）
      // damping   0.22      → damp  8.8（越大越不摇）
      // 更保守：避免高刚度 + 低阻尼导致震荡发散（散架）
      stiff: Math.min(18, Math.max(4, sVal * 16)),
      damp: Math.min(14, Math.max(6, dVal * 45)),
      // 尾巴（flag 3）比翅膀（flag 1）更软、甩得更明显
      lagSec: flag === 3 ? 0.08 : 0.045,
      // 受限摆动轴：来自 chain2 的 angleLimitDirection（四元数 → 轴）。
      // 缺失时退化为绕 X 轴，limit 默认 0.5rad（约 29°）。
      swingAxis: axis && (axis[0] || axis[1] || axis[2])
        ? new THREE.Vector3(axis[0], axis[1], axis[2]).normalize()
        : new THREE.Vector3(1, 0, 0),
      // 游戏给的是「最大允许角度」（最大到 90°），但游戏是物理积分逐帧收敛的。
      // 我们的二阶跟随会把角度顶到上限，直接沿用会「稍快一点整个模型就散」。
      // 先压到游戏值的 12%（约 5.4°），保证不散架。
      swingLimit: (limit && limit > 0.01 ? limit : 0.5) * 0.12,
      radius: Math.max(0, radius),
      drop: Math.max(0, drop),
      prevParent: new THREE.Quaternion(),
      init: false,
    }
  }

  /** 物理总强度 0~1（工坊滑块用；0 = 完全关闭物理） */
  private strength = 1

  /** 地面碰撞参数：模型世界 Y、开关、强度、无 radius 骨骼的贴地余量 */
  private groundY = 0
  private groundEnabled = true
  private groundStrength = 1
  private groundMinRadius = 0.01
  /** 本帧被地面修正的骨骼数（诊断） */
  private lastGroundClamped = 0
  /** 本帧被身体碰撞修正的骨骼数（诊断） */
  private lastBodyClamped = 0

  setStrength(v: number): void {
    this.strength = Math.max(0, Math.min(1.5, v))
  }

  /** 地面碰撞开关（工坊滑块用）。关掉就是「毛发可以垂到地下」的旧行为。 */
  setGroundCollision(enabled: boolean): void {
    this.groundEnabled = enabled
  }

  /** 地面高度（模型世界 Y）。模型放在 y=0 时保持 0 即可。 */
  setGroundY(y: number): void {
    this.groundY = y
  }

  /** 地面碰撞强度 0~1（1 = 完全压到地面以上，0 = 不修正） */
  setGroundStrength(v: number): void {
    this.groundStrength = Math.max(0, Math.min(1, v))
  }

  /** 地面碰撞诊断：返回被地面修正过的骨骼数（本帧） */
  get groundClampedCount(): number {
    return this.lastGroundClamped
  }

  /** 身体碰撞诊断：返回被身体胶囊修正过的骨骼数（本帧） */
  get bodyClampedCount(): number {
    return this.lastBodyClamped
  }

  /** 告诉系统哪些骨骼有动画。每次换动作/加动作库都要重新设一次。 */
  setAnimatedNames(names: Iterable<string>): void {
    this.animated = new Set(names)
    // 链尾的子孙通常也没动画（em124 的尾尖 B149/B150 不在 spn2 链里），
    // 不把它们纳进来的话尾巴最后两个节段仍然僵死。只收「同样没有动画」的直系子孙。
    for (const j of this.joints.slice()) {
      if (this.animated.has(j.bone.name)) continue
      let cur: THREE.Object3D = j.bone
      for (let depth = 0; depth < 8; depth++) {
        const next = cur.children.find(
          (c) => (c as THREE.Bone).isBone && !this.animated.has(c.name)
            && !this.joints.some((x) => x.bone === c),
        )
        if (!next) break
        this.joints.push(this.makeJoint(
            next, j.rawStiff, j.rawDamp, j.flag,
            [j.swingAxis.x, j.swingAxis.y, j.swingAxis.z], j.swingLimit, j.radius, j.drop,
          ))
        cur = next
      }
    }
    for (const j of this.joints) j.init = false
  }

  get count(): number {
    return this.joints.length
  }

  /** 走物理而不是延迟跟随的骨骼数（0 = 全都只有动画） */
  get physicalCount(): number {
    let n = 0
    for (const j of this.joints) if (!this.animated.has(j.bone.name)) n++
    return n
  }

  /** 必须在 mixer.update() 之后调用；只改这些链骨骼的 local quaternion */
  update(dt: number): void {
    if (!(dt > 0)) return
    const step = Math.min(dt, MAX_DT)
    for (const j of this.joints) {
      if (this.animated.has(j.bone.name)) this.followAnim(j, step)
      else this.simulate(j, step)
    }
    this.applyGroundCollision()
    this.applyBodyCollision()
  }

  /** 使用 mixer 刚求值的参考姿态初始化动画骨，物理骨等正常积分时再初始化。 */
  captureAnimatedStartup(): void {
    for (const j of this.joints) {
      if (!j.init && this.animated.has(j.bone.name)) this.followAnim(j, 0)
    }
  }

  /** 只执行已有身体碰撞约束，供共享 chain2 适配器复用；不运行弹簧积分。 */
  applyBodyConstraints(allowedBones?: ReadonlySet<string>): void {
    this.applyBodyCollision(allowedBones)
  }

  reset(): void {
    for (const j of this.joints) {
      j.init = false
      j.swingVec.set(0, 0, 0)
      j.vel.set(0, 0, 0)
      j.q.copy(j.restQ)
      j.bone.quaternion.copy(j.restQ)
    }
  }

  /**
   * 身体碰撞：chain2 的 chainModelCollision（胶囊/球）。
   * 对每个链骨检查与胶囊的距离，穿透时绕父骨旋转把骨骼推出。
   * 数据侧只有少数碰撞体（ch90_082 只有 1 个 Tail3-Tail4 胶囊），主要防尾巴毛与尾巴根互穿。
   */
  bodyCollisionEnabled = true

  private applyBodyCollision(allowedBones?: ReadonlySet<string>): void {
    this.lastBodyClamped = 0
    if (this.strength <= 1e-4 || !this.bodyCollisionEnabled || !this.colliders.length) return
    for (const j of this.joints) {
      const bone = j.bone
      if (allowedBones && !allowedBones.has(bone.name)) continue
      bone.updateWorldMatrix(true, false)
      _bP.setFromMatrixPosition(bone.matrixWorld)
      const boneR = Math.max(0.08, j.radius)
      for (const c of this.colliders) {
        c.a.updateWorldMatrix(true, false)
        _bA.copy(c.aPos).applyMatrix4(c.a.matrixWorld)
        if (c.b) {
          c.b.updateWorldMatrix(true, false)
          _bB.copy(c.bPos).applyMatrix4(c.b.matrixWorld)
        } else {
          _bB.copy(_bA)
        }
        _bAB.subVectors(_bB, _bA)
        const abLen2 = _bAB.lengthSq()
        let t = 0
        if (abLen2 > 1e-9) {
          _bV1.subVectors(_bP, _bA)
          t = Math.max(0, Math.min(1, _bV1.dot(_bAB) / abLen2))
        }
        _bC.copy(_bA).addScaledVector(_bAB, t)
        const r = c.radius + (c.endRadius - c.radius) * t
        _bOut.subVectors(_bP, _bC)
        const dist = _bOut.length()
        const need = r + boneR
        if (dist >= need || dist < 1e-6) continue
        _bOut.multiplyScalar((need - dist + 1e-3) / dist)
        const parent = bone.parent
        if (!parent) continue
        // 碰撞修正实际旋转的是 parent，不能越过物理链去转动画骨或躯干。
        if (allowedBones && !allowedBones.has(parent.name)) continue
        parent.updateWorldMatrix(true, false)
        _bPp.setFromMatrixPosition(parent.matrixWorld)
        _bV1.subVectors(_bP, _bPp)
        _bV2.copy(_bV1).add(_bOut)
        if (_bV1.lengthSq() < 1e-9 || _bV2.lengthSq() < 1e-9) continue
        const ang = _bV1.angleTo(_bV2)
        if (ang < 1e-5) continue
        _bAxis.crossVectors(_bV1, _bV2)
        if (_bAxis.lengthSq() < 1e-10) continue
        _bAxis.normalize()
        _bRc.setFromAxisAngle(_bAxis, Math.min(ang, Math.PI * 0.5))
        const pp = parent.parent
        if (!pp) continue
        pp.updateWorldMatrix(true, false)
        _bWpp.setFromRotationMatrix(pp.matrixWorld)
        _bLocal.copy(_bWpp).invert().multiply(_bRc).multiply(_bWpp)
        parent.quaternion.premultiply(_bLocal)
        parent.updateWorldMatrix(false, true)
        this.lastBodyClamped++
      }
    }
  }

  /**
   * 地面碰撞：把「骨骼末端低于地面」的链节绕水平轴抬起来。
   *
   * 动机：趴姿待机（00_055_Loop）时毛发/鳍/尾巴在 mot 里是垂到地下的（蒙皮最低点 -0.88m），
   * 游戏靠 chain2 的碰撞在运行时把它们托在地面上；我们没有碰撞就会穿地。
   *
   * 做法：对每个关节取「本节骨骼头 → 子骨骼头」这一段，若子端 Y < groundY + radius，
   * 就绕 `d × Y`（水平轴）旋转 delta，把子端抬到地面以上；每帧重算，不参与弹簧积分。
   */
  private applyGroundCollision(): void {
    this.lastGroundClamped = 0
    if (this.strength <= 1e-4 || !this.groundEnabled || this.groundStrength <= 1e-4) return
    const ground = this.groundY
    for (const j of this.joints) {
      const bone = j.bone
      // 目标：骨骼位置 ≥ ground + drop（drop = 毛发网格相对骨骼的下探距离，让毛发顶点贴地）
      const need = Math.max(j.drop, j.radius, this.groundMinRadius)
      const minY = ground + need
      bone.updateWorldMatrix(true, false)
      _gP.setFromMatrixPosition(bone.matrixWorld)
      if (_gP.y >= minY) continue
      const parent = bone.parent
      if (!parent) continue
      parent.updateWorldMatrix(true, false)
      _gPp.setFromMatrixPosition(parent.matrixWorld)
      _gD.subVectors(_gP, _gPp)
      const len = _gD.length()
      if (len < 1e-6) continue
      const cur = Math.asin(Math.max(-1, Math.min(1, _gD.y / len)))
      const want = Math.asin(Math.max(-1, Math.min(1, (minY - _gPp.y) / len)))
      let delta = (want - cur) * this.groundStrength
      if (delta <= 1e-5) continue
      delta = Math.min(delta, Math.PI * 0.5)
      // 轴 = d × Y：正向旋转会增加 d.y
      _gAxis.set(-_gD.z, 0, _gD.x)
      if (_gAxis.lengthSq() < 1e-10) continue
      _gAxis.normalize()
      _gRc.setFromAxisAngle(_gAxis, delta)
      // 让父骨绕自身头旋转（世界修正 Rc → 父骨局部 = Wpp^-1 × Rc × Wpp）
      const pp = parent.parent
      if (!pp) continue
      pp.updateWorldMatrix(true, false)
      _gWpp.setFromRotationMatrix(pp.matrixWorld)
      _gLocal.copy(_gWpp).invert().multiply(_gRc).multiply(_gWpp)
      parent.quaternion.premultiply(_gLocal)
      parent.updateWorldMatrix(false, true)
      this.lastGroundClamped++
    }
  }

  /** 有动画：一阶低通延迟跟随（原实现） */
  private followAnim(j: Joint, dt: number): void {
    const qAnim = j.bone.quaternion
    if (!j.init || this.strength <= 1e-4) {
      j.q.copy(qAnim)
      j.init = true
      return
    }
    const alpha = 1 - Math.exp(-j.k * dt)
    j.q.slerp(qAnim, alpha)
    qAnim.copy(j.q)
  }

  /**
   * 没动画：把「父骨角速度 × 滞后时间常数」当成目标偏转，用二阶跟随逼近。
   *
   * 用「目标 + 弹簧阻尼」而不是「冲量积分」，是因为冲量式在帧率变化时会累积、
   * 容易撞上限幅；这种写法天然稳定（dt 小就收敛，父骨停下后自然回位）。
   */
  private simulate(j: Joint, dt: number): void {
    const parent = j.bone.parent
    if (!parent) return
    // 关键：必须用**世界**旋转，不能用 parent.quaternion（局部）。
    // 拖拽旋转模型时转的是 modelRoot（场景根）的世界变换，
    // 不会进入任何骨骼的局部 quaternion —— 用局部旋转算角速度恒为 0，
    // 表现就是「完全没有物理」（实测踩过这个坑）。
    parent.updateWorldMatrix(true, false)
    _pqWorld.setFromRotationMatrix(parent.matrixWorld)
    const pq = _pqWorld
    if (!j.init) {
      j.prevParent.copy(pq)
      j.swingVec.set(0, 0, 0)
      j.vel.set(0, 0, 0)
      j.init = true
      j.bone.quaternion.copy(j.restQ)
      return
    }

    // 父骨本帧转了多少（局部空间）→ 角速度
    _dq.copy(pq).multiply(_parentInv.copy(j.prevParent).invert())
    j.prevParent.copy(pq)
    const ang = qAngle(_dq)
    if (ang > 1e-5) {
      const s = Math.sqrt(Math.max(1e-8, 1 - Math.min(1, Math.abs(_dq.w)) ** 2))
      const sign = _dq.w < 0 ? -1 : 1
      _axis.set((_dq.x / s) * sign, (_dq.y / s) * sign, (_dq.z / s) * sign)
      // _axis 是世界轴 → 转到父骨局部空间
      _pqWorldInv.copy(_pqWorld).invert()
      _axis.applyQuaternion(_pqWorldInv)
      if (ang / dt > this.maxOmegaSeen) this.maxOmegaSeen = ang / dt
      // 关键：只取「父骨转动沿本骨骼受限轴的分量」。
      // 游戏是靠 angleLimitDirection 把摆动约束在一个轴上（而不是自由扭），
      // 这样骨骼只朝一个方向甩，不会把蒙皮扭成麻花（表现为「拉长」）。
      // j.swingAxis 是「限制锥的中心轴」= 骨骼的**世界朝向**
      // （来自 chain2 的 angleLimitDirection 四元数旋转 (0,1,0)）。
      // 实测这批骨骼的 coneAxis 几乎都指向 (-1,0,0) —— 说明它是世界方向，
      // 而 bone.quaternion 是相对父骨的局部旋转（restQ 全是单位四元数），
      // 两者不在同一空间。必须先转到父骨局部空间。
      _coneLocal.copy(j.swingAxis).applyQuaternion(_pqWorldInv)
      if (_coneLocal.lengthSq() < 1e-8) _coneLocal.set(1, 0, 0)
      _coneLocal.normalize()
      // 摆动轴 = 垂直于锥轴的那根轴（绕锥轴转 = 自扭，必然扭曲）
      _perpAxis.crossVectors(_coneLocal, _boneUp)
      if (_perpAxis.lengthSq() < 1e-8) _perpAxis.crossVectors(_coneLocal, _boneSide)
      if (_perpAxis.lengthSq() < 1e-8) _perpAxis.set(1, 0, 0)
      _perpAxis.normalize()
      const proj = _axis.dot(_perpAxis)
      _target.copy(_perpAxis).multiplyScalar(-proj * (ang / dt) * j.lagSec * this.strength)
      const lim = j.swingLimit
      if (_target.length() > lim) _target.setLength(lim)
    } else {
      _target.set(0, 0, 0)
    }

    // 二阶跟随（半隐式欧拉）：a = (target - swing)*k - v*c
    _acc.copy(_target).sub(j.swingVec).multiplyScalar(j.stiff)
    _acc.addScaledVector(j.vel, -j.damp)
    j.vel.addScaledVector(_acc, dt)
    j.swingVec.addScaledVector(j.vel, dt)
    // 限制在游戏给的 angleLimitRad 内（不再用全局 MAX_SWING）
    const lim2 = j.swingLimit * Math.min(1, this.strength)
    if (j.swingVec.length() > this.maxSwingSeen) this.maxSwingSeen = j.swingVec.length()
    if (j.swingVec.length() > lim2) j.swingVec.setLength(lim2)
    if (j.vel.length() > MAX_VEL) j.vel.setLength(MAX_VEL)

    const a = j.swingVec.length()
    if (a > 1e-6 && this.strength > 1e-4) {
      _step.setFromAxisAngle(_axis2.copy(j.swingVec).divideScalar(a), a)
      j.bone.quaternion.copy(j.restQ).multiply(_step)
    } else {
      j.bone.quaternion.copy(j.restQ)
    }
  }

  /** 诊断：每个关节当前是「物理」还是「跟随」，以及 swing 偏角（度） */
  debugState(): { name: string; physical: boolean; swingDeg: number; vel: number }[] {
    return this.joints.map((j) => ({
      name: j.bone.name,
      physical: !this.animated.has(j.bone.name),
      swingDeg: (j.swingVec.length() * 180) / Math.PI,
      vel: j.vel.length(),
    }))
  }

  dispose(): void {
    this.joints = []
    this.animated.clear()
  }
}
