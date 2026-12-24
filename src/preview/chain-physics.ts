/**
 * chain2 物理：世界空间求解器。
 *
 * 关键认知（踩了很多坑才确认）：
 *   1. 这些骨骼的 rest 朝向是 **+Y**（所有 translate 都是 [0,0.3,0]/[0,0.55,0] 沿 Y），
 *      且 restQ 全为单位四元数。
 *   2. chain2 的 angleLimitDirection 转出来的 coneAxis 实测几乎都是 **(-1,0,0)**，
 *      与骨骼方向（+Y）**垂直** —— 所以它不是「骨骼该朝哪」，
 *      而是「骨骼允许往哪个方向弯」= 摆动方向。
 *   3. 因此：**摆动轴 = cross(骨骼方向, coneAxis)**（垂直于两者的那根轴），
 *      angleLimitRad 是沿这个方向允许摆的最大角度。
 *   4. 驱动力来自**父骨的世界角速度**在该摆动轴上的投影（惯性滞后），
 *      **绝对不能**把骨骼「拉向 coneAxis」—— 那会让每根骨骼强转 90°，整个模型散架。
 */

import * as THREE from 'three'

export interface ChainSegment {
  bone: string
  /** 摆动轴（铰链轴，模型空间，来自 angleLimitDirection 四元数旋转 (0,1,0)） */
  axis?: [number, number, number] | null
  /** 沿该方向允许的最大角度（弧度，angleLimitRad） */
  limit?: number
  stiffness?: number
  damping?: number
  /** gravityCoef（节点级） */
  gravity?: number
  /** chainSettings 里的真实重力（米/秒²，负数向下，实测 -30） */
  gravityY?: number
  /** chainSettings 里的弹力（实测 0.02） */
  springForce?: number
  /**
   * chainSettings.secondDamping（二次阻尼，实测 0.05；physics2.py 2026-11-24 起写入）。
   * 阻力 ∝ 速度平方，用于「快速甩动时迅速停住」，与线性 damping 并联使用。
   */
  secondDamping?: number
  /**
   * 弹簧最大速度（chainSettings.springMaxVelocity，082 全为 0 = 不限）。
   * 0 时不生效；非 0 时作为速度硬上限。
   */
  springMaxVelocity?: number
  /**
   * 弹簧限制率（chainSettings.springLimitRate，082 仅 id=1 为 0.08）。
   * 0 时不生效；非 0 时按该比例限制每步的 swing 增量，抑制回弹过冲。
   */
  springLimitRate?: number
  /** 碰撞最大速度（chainSettings.collideMaxVelocity，082 全为 0；预留，当前未消费） */
  collideMaxVelocity?: number
  /** 摩擦（chainSettings.friction，082 全为 0；预留，当前未消费） */
  friction?: number
  /** 冲击吸收（chainSettings.shockAbsorptionRate，082 全为 0；预留，当前未消费） */
  shockAbsorptionRate?: number
  /** 碰撞半径（chain2 collisionRadius，0 = 不碰撞） */
  radius?: number
  /** 碰撞形状：0=球 1=胶囊 */
  shape?: number
  /** 运动力（chainSettings.motionForce）：被角色动作带动的强度。实测只有毛是 10，其余 0 */
  motionForce?: number
  /** 毛发网格相对骨骼的下探距离（地面碰撞用；physics2.py 写入） */
  drop?: number
}

export interface ChainSpec {
  node: string
  segments?: ChainSegment[]
  axis?: [number, number, number]
  limit?: number
}

interface Joint {
  bone: THREE.Object3D
  /** 摆动轴（模型空间，直接用 angleLimitDirection，不再做 cross） */
  bendAxisLocal: THREE.Vector3
  /** 允许的最大摆动角 */
  limit: number
  /** 回弹力（chainSettings.springForce，游戏真实字段） */
  springForce: number
  damp: number
  /**
   * 二次阻尼系数（chainSettings.secondDamping，2026-11-24 接入）。
   * 阻力 = secondDamp · |v| · v：速度越大衰减越强，做出「甩一下迅速停住」的手感；
   * 单线性阻尼只能让所有速度等比衰减，快慢一个样。
   */
  secondDamp: number
  /** 弹簧最大速度（0 = 不限；chainSettings.springMaxVelocity） */
  springMaxVelocity: number
  /** 弹簧限制率（0 = 不限制；chainSettings.springLimitRate） */
  springLimitRate: number
  /** chainSettings 的真实重力（米/秒²，负向下） */
  gravityY: number
  /** 骨骼的实际局部朝向（指向第一个子骨；有些骨骼是反的，比如 Jaw 朝 -Y） */
  boneDirLocal: THREE.Vector3
  /** 平滑后的父骨角速度（低通），避免关键帧处的速度突变引起抖动 */
  omegaSmooth: THREE.Vector3
  /** 世界空间的 swing（axis * angle） */
  swing: THREE.Vector3
  vel: THREE.Vector3
  restQ: THREE.Quaternion
  prevParentWorldQ: THREE.Quaternion
  init: boolean
  /** 碰撞半径（0 = 不碰撞） */
  radius: number
  /**
   * 毛发/鳍网格相对骨骼的下探距离（chain2 每骨 `drop`，extras.spring 里烘焙）。
   * 地面碰撞用它把骨骼抬到「毛发顶点刚好贴地」的高度；0 = 不参与地面约束。
   */
  drop: number
  /** 所属链序号（碰撞时跳过同链） */
  chainId: number
  /** 跟随系数，由 motionForce 换算（10 -> 0.15，0 -> 0） */
  lag: number
  /** 父 joint 的 swing，供链内惯性传播 */
  parentSwing: THREE.Vector3
  /** 父->子传播系数 */
  prop: number
}

/** 再压一道安全系数：游戏给的是「最大允许角」，我们的跟随会顶到边界 */
// 权重修好后（boneRemapList 映射正确）物理只影响局部，可以放心用游戏的原始 angleLimitRad
const LIMIT_SCALE = 1.0
const MAX_DT = 1 / 30
const MAX_VEL = 8
// 工坊预览参数。每米/秒对应的滞后角（弧度），最终仍受模型的关节角限制。
const PREVIEW_DRAG = 0.9
const MAX_PREVIEW_DRAG = THREE.MathUtils.degToRad(18)
// 泡狐毛发链原始映射 k=3、d=6 对步伐响应很慢。仅在工坊播放时用近临界阻尼。
const FUR_PREVIEW_K = 81
const FUR_PREVIEW_DAMP = 16
// 限制平移和转动叠加后的幅度，100% 对应 10°，仍服从模型更小的限角。
const FUR_PREVIEW_LIMIT = THREE.MathUtils.degToRad(10)
/** 世界重力方向：工坊是 Y-up，所以重力朝 -Y */
const WORLD_DOWN = new THREE.Vector3(0, -1, 0)
/** 骨骼默认方向（glTF 骨骼沿 +Y） */
const BONE_UP = new THREE.Vector3(0, 1, 0)

const _modelQ = new THREE.Quaternion()
const _parentQ = new THREE.Quaternion()
const _parentInv = new THREE.Quaternion()
const _dq = new THREE.Quaternion()
const _swingQ = new THREE.Quaternion()
const _localStep = new THREE.Quaternion()
const _axis = new THREE.Vector3()
const _target = new THREE.Vector3()
const _acc = new THREE.Vector3()
const _omega = new THREE.Vector3()
const _boneDir = new THREE.Vector3()
const _gravAxis = new THREE.Vector3()
const _pivot = new THREE.Vector3()
// 地面碰撞临时量（移植自 spring-bone.ts 的 applyGroundCollision）
const _gP = new THREE.Vector3()
const _gPp = new THREE.Vector3()
const _gD = new THREE.Vector3()
const _gAxis = new THREE.Vector3()
const _gRc = new THREE.Quaternion()
const _gWpp = new THREE.Quaternion()
const _gLocal = new THREE.Quaternion()

export class ChainPhysics {
  /** 最近一次碰撞检测的结果：互相穿插的关节对数 */
  collisionReport = 0

  /**
   * 碰撞检测降频间隔（帧）。碰撞检测**纯诊断、不参与求解**，却是 O(n²)
   * （带 radius 的关节 n 可达 68~243，最坏 ~3 万次距离计算），
   * 默认每 30 帧算一次足够；中间帧沿用上次结果（不清零，避免诊断报告闪烁）。
   * <= 0 表示每帧都算（旧行为，A/B 对比用）。
   */
  private collisionCheckInterval = 30
  /** update() 帧计数，只用于上面的降频 */
  private collisionFrame = 0
  /** 复用：参与碰撞检测的关节（radius > 0），joints 不变时只建一次 */
  private collisionJoints: Joint[] = []
  /** 复用：每个关节的世界坐标（与 collisionJoints 同下标；按需扩容，之后只写值） */
  private collisionPos: THREE.Vector3[] = []
  /** collisionJoints 缓存是否有效（dispose 后失效） */
  private collisionCacheValid = false

  /**
   * 碰撞检测：只统计「不同链之间、距离小于半径和」的关节对数。
   *
   * chain2 里 68/243 个节点带 collisionRadius（0.1/0.2/0.3 三档），
   * 这是游戏防止鳍/毛互相穿模的数据。先把它读进来并量化穿模程度，
   * 再决定推开策略（直接改 swing 会让表现变硬，需要更谨慎）。
   *
   * 分配优化（#18）：参与检测的关节列表与世界坐标向量都复用实例字段，
   * `getWorldPosition(target)` 直接写进预分配向量 —— 不再每次调用 new 一堆 Vector3。
   */
  private detectCollisions(): number {
    if (!this.collisionCacheValid) {
      this.collisionJoints = this.joints.filter((j) => j.radius > 0)
      for (let i = this.collisionPos.length; i < this.collisionJoints.length; i++) {
        this.collisionPos.push(new THREE.Vector3())
      }
      this.collisionCacheValid = true
    }
    const list = this.collisionJoints
    const n = list.length
    if (n < 2) return 0
    const pos = this.collisionPos
    for (let i = 0; i < n; i++) {
      list[i].bone.getWorldPosition(pos[i])
    }
    let hits = 0
    for (let i = 0; i < n; i++) {
      for (let k = i + 1; k < n; k++) {
        if (list[i].chainId === list[k].chainId) continue
        const d = pos[i].distanceTo(pos[k])
        if (d < list[i].radius + list[k].radius) hits++
      }
    }
    return hits
  }

  private joints: Joint[] = []
  private strength = 1
  private root: THREE.Object3D
  /**
   * chain2 组件级的积分器配置（2026-11-17 C2）：
   * 旧产物没有这两个字段 → 用 0，退回「4 子步」的保守值。
   * 新产物由 physics2.py 写入（`extras.spring.calculateMode/calculateStepTime`）。
   */
  private calcMode = 0
  private calcStepTime = 0
  /** 地面碰撞（A3，2026-11-17）：毛发/鳍/尾巴不要垂到地下 */
  groundY = 0
  groundEnabled = true
  groundStrength = 1

  constructor(root: THREE.Object3D,
    spec: { chains?: ChainSpec[]; calculateMode?: number; calculateStepTime?: number; groundY?: number }) {
    this.root = root
    this.calcMode = Number(spec?.calculateMode) || 0
    this.calcStepTime = Number(spec?.calculateStepTime) || 0
    this.groundY = Number(spec?.groundY ?? 0) || 0
    const byName = new Map<string, THREE.Object3D>()
    root.traverse((o) => { if (o.name) byName.set(o.name, o) })

    const chains = spec?.chains ?? []
    let _chainIdx = 0
    for (const c of chains) {
      _chainIdx++
      const segs: ChainSegment[] = c.segments && c.segments.length
        ? c.segments
        : [{ bone: c.node, axis: c.axis, limit: c.limit }]
      for (const sg of segs) {
        const bone = byName.get(sg.bone)
        if (!bone) continue
        const ax = sg.axis
        // axis 本身就是「摆动轴 / 铰链轴」（世界空间，来自 angleLimitDirection）。
        // 已用插件的 RE_CHAIN_NODE_FRAME 验证：这批骨骼的轴 ≈ (-1,0,0)，
        // 而链方向 ≈ (0,0.588,0.809)（在 YZ 平面），两者垂直 ——
        // 绕 X 轴摆 = 链在 YZ 平面内前后摆动，完全自洽。
        const bendAxis = ax && (ax[0] || ax[1] || ax[2])
          ? new THREE.Vector3(ax[0], ax[1], ax[2]).normalize()
          : new THREE.Vector3(1, 0, 0)
        const lim = (sg.limit && sg.limit > 0.01 ? sg.limit : 0.5) * LIMIT_SCALE
        this.joints.push({
          bone,
          bendAxisLocal: bendAxis,
          limit: lim,
          // 刚度完全由游戏的 springForce 决定（实测 0.02）。
          // springForce 为 0 时就是「无回弹」——只靠 damping 衰减，不编造刚度。
          springForce: Math.min(20, Math.max(0, (sg.springForce ?? 0) * 600)),
      // 二次阻尼：游戏的 secondDamping 实测 0.05。线性阻尼是 damping×45（0.22→9.9），
      // 二次项按速度平方增长，系数取 ×20（0.05→1.0）：v=1 时额外阻力 1.0、v=2 时 4.0，
      // 在「快速甩动」时才明显、慢速漂移时几乎不影响。
      secondDamp: Math.min(8, Math.max(0, (sg.secondDamping ?? 0.05) * 20)),
      // 弹簧限速/限率：082 上 springMaxVelocity=0（不限）、springLimitRate 只有 1 条链 0.08，
      // 所以当前模型上这俩几乎无感；作用是让其他模型给了非零值时能直接生效。
      springMaxVelocity: Math.max(0, sg.springMaxVelocity ?? 0),
      springLimitRate: Math.min(0.95, Math.max(0, sg.springLimitRate ?? 0)),
          // damping 现在来自 chainSettings 的真实值（0.12），映射到 6~14 的区间
          damp: Math.min(14, Math.max(6, (sg.damping ?? 0.22) * 45)),
          gravityY: sg.gravityY ?? 0,
          radius: sg.radius ?? 0,
          drop: sg.drop ?? 0,
          chainId: _chainIdx,
          // lag 不再是手调常数：由游戏的 motionForce 决定。
          // motionForce=10（毛，30 条链）-> 0.15；
          // motionForce=0（鳍/Jaw/须，46 条链）-> 0，即不跟随动作。
          // 这正对应游戏的语义「毛跟动作走，鳍靠重力」。
          lag: Math.min(0.15, Math.max(0, (sg.motionForce ?? 0) / 10) * 0.15),
      parentSwing: new THREE.Vector3(),
      // 传播系数：子节点继承父节点摆动的一部分。
      // 0.55 是经验值 —— 太大整条链同相摆动（像一根硬棍），
      // 太小惯性传不下去（回到「各自为战」）。
      prop: 0.55,
          // 骨骼实际朝向 = 第一个子骨的方向。不能假设 +Y：
          // 例如 Jaw 的 translate 是 (0,-0.38,0)，它是朝下的，用 +Y 会把重力算反。
          boneDirLocal: (() => {
            const ch = bone.children.find((o) => (o as { isBone?: boolean }).isBone === true)
            if (ch) {
              const v = ch.position.clone()
              if (v.lengthSq() > 1e-10) return v.normalize()
            }
            return BONE_UP.clone()
          })(),
          omegaSmooth: new THREE.Vector3(),
          swing: new THREE.Vector3(),
          vel: new THREE.Vector3(),
          restQ: bone.quaternion.clone(),
          prevParentWorldQ: new THREE.Quaternion(),
          init: false,
        })
      }
    }
  }

  /** 有动画通道的骨骼名。这些骨骼走动画，物理不干预（否则互相覆盖） */
  private animated = new Set<string>()
  private previewRotations: ReadonlyMap<string, THREE.Quaternion> = new Map()
  private previewApplied = new Set<Joint>()
  private previewRoots = new Map<Joint, { previous: THREE.Vector3; drag: THREE.Vector3; ready: boolean; fur: boolean }>()

  get count(): number { return this.joints.length }

  /** 诊断：所有关节当前的最大摆动角（度） */
  get maxSwingDeg(): number {
    let m = 0
    for (const j of this.joints) m = Math.max(m, j.swing.length())
    return (m * 180) / Math.PI
  }

  /** 诊断：当前强度 */
  get strengthValue(): number { return this.strength }
  get physicalCount(): number { return this.joints.length }
  /**
   * 告诉物理「哪些骨骼有动画」。这些骨骼走动画、物理跳过。
   * 实测 082 的动画 215 通道和物理 243 节有 102 个重叠，
   * 不跳过的话物理会覆盖动画的旋转。
   */
  setAnimatedNames(names: Iterable<string>, previewRotations: ReadonlyMap<string, THREE.Quaternion> = new Map(),
    followPreviewRoots = false, followFur = false): void {
    this.restorePreviewRotations()
    this.animated = new Set(names)
    this.previewRotations = previewRotations
    this.previewRoots.clear()
    if (followPreviewRoots || followFur) {
      for (const joint of this.joints) {
        const name = joint.bone.name
        const fur = followFur && /_fur\d*_CH_00$/i.test(name) && joint.lag > 0 && !this.animated.has(name)
        if (fur || (followPreviewRoots && name.endsWith('_00') && previewRotations.has(name) && joint.lag === 0)) {
          this.previewRoots.set(joint, { previous: new THREE.Vector3(), drag: new THREE.Vector3(), ready: false, fur })
        }
      }
    }
  }

  /** 走物理（而非动画）的关节数 */
  get physicalCount2(): number {
    let n = 0
    for (const j of this.joints) if (!this.animated.has(j.bone.name) || this.previewRotations.has(j.bone.name)) n++
    return n
  }
  /** 复位所有摆动（模型归位时用） */
  reset(): void {
    this.restorePreviewRotations()
    for (const j of this.joints) {
      j.swing.set(0, 0, 0)
      j.vel.set(0, 0, 0)
      j.omegaSmooth.set(0, 0, 0)
      j.init = false
      j.bone.quaternion.copy(this.previewRotations.get(j.bone.name) ?? j.restQ)
    }
  }

  /** bone -> joint，用于找父 joint */
  private jointByBone = new Map<string, Joint>()

  dispose(): void {
    this.joints = []
    this.jointByBone.clear()
    this.previewApplied.clear()
    this.previewRoots.clear()
    this.previewRotations = new Map()
    this.collisionJoints = []
    this.collisionCacheValid = false
  }
  setStrength(v: number): void {
    this.strength = Math.max(0, Math.min(1.5, v))
    if (this.strength <= 1e-4) this.restorePreviewRotations()
  }

  private restorePreviewRotations(): void {
    for (const pivot of this.previewRoots.values()) pivot.ready = false
    for (const joint of this.previewApplied) {
      joint.bone.quaternion.copy(this.previewRotations.get(joint.bone.name) ?? joint.restQ)
      joint.swing.set(0, 0, 0)
      joint.vel.set(0, 0, 0)
      joint.omegaSmooth.set(0, 0, 0)
      joint.init = false
    }
    this.previewApplied.clear()
  }

  /**
   * 设置碰撞诊断的降频间隔（帧）：`n <= 0` = 每帧都算（旧行为，便于对比）。
   * 只影响 `collisionReport` 这个诊断量，不影响物理求解；改间隔时重置帧计数，
   * 下一次 update() 立即重新算一次。
   */
  setCollisionCheckInterval(n: number): void {
    const v = Number(n)
    this.collisionCheckInterval = Number.isFinite(v) ? Math.max(0, Math.floor(v)) : 30
    this.collisionFrame = 0
  }

  /** 必须在 mixer.update() 之后调用 */
  update(dt: number, previewSecondaryMotion = false): void {
    if (!(dt > 0) || this.joints.length === 0) return
    const total = Math.min(dt, MAX_DT)
    const strength = this.strength
    // 高于 100% 只放大惯性。自然下垂和关节限幅保持模型的基准值。
    const poseStrength = Math.min(1, strength)
    // 保留 60 Hz 每帧 0.25 的混合量，并按实际积分时长换算低通衰减。
    const omegaAlpha = 1 - Math.pow(0.75, total * 60)

    // 多子步积分 —— 对应游戏 Chain2.CalculateMode / CalculateStepTime（C2，2026-11-17）。
    //
    // 旧实现固定 4 子步：依据是 REFramework 实测 em0082 的 CalculateMode 属 Quality 档，
    // 但游戏的具体子步数（get_CalculateStepFrame）在 Lua 层读不到（via.* 是 native）。
    // 现在 physics2.py 会把 chain2 头里的 calculateMode / calculateStepTime 写进
    // extras.spring，这里据此决定：
    //   - 有有效 stepTime（0.002~0.05s）→ 子步数 = dt / stepTime（1~8，夹紧）；
    //   - 否则若 calculateMode==3（Quality）→ 4 子步；
    //   - 否则 2 子步（低档）。
    // 旧产物没有这两个字段 → 保持原来的 4 子步，行为不变。
    let SUB = 4
    if (this.calcStepTime > 0.002 && this.calcStepTime < 0.05) {
      SUB = Math.max(1, Math.min(8, Math.round(total / this.calcStepTime)))
    } else if (this.calcMode === 3) {
      SUB = 4
    } else if (this.calcMode > 0) {
      SUB = 2
    }
    const step = total / SUB
    this.root.updateWorldMatrix(true, true)
    _modelQ.setFromRotationMatrix(this.root.matrixWorld)
    // 每帧只采一次链根。横向速度产生反向弯曲，沿链方向的移动不扭转骨骼。
    // 由现有弹簧积分、阻尼和父链传播处理后续运动，不给子骨重复施力。
    for (const [j, state] of this.previewRoots) {
      const base = state.fur ? j.restQ : this.previewRotations.get(j.bone.name)
      const parent = j.bone.parent
      state.drag.set(0, 0, 0)
      if (!previewSecondaryMotion || strength <= 1e-4 || !base || !parent) {
        state.ready = false
        continue
      }
      _pivot.setFromMatrixPosition(j.bone.matrixWorld)
      if (state.ready) {
        _parentQ.setFromRotationMatrix(parent.matrixWorld)
        _boneDir.copy(j.boneDirLocal).applyQuaternion(base).applyQuaternion(_parentQ).normalize()
        state.drag.subVectors(_pivot, state.previous).cross(_boneDir)
          .multiplyScalar(PREVIEW_DRAG * strength / dt).clampLength(0, MAX_PREVIEW_DRAG * poseStrength)
      }
      state.previous.copy(_pivot)
      state.ready = true
    }
    // 建 bone->joint 索引（每帧重建，joints 数量不变时成本可忽略）
    if (this.jointByBone.size !== this.joints.length) {
      this.jointByBone.clear()
      for (const j of this.joints) this.jointByBone.set(j.bone.name, j)
    }

    // 每个子步开始前，把父 joint 的 swing 快照到子 joint 的 parentSwing
    for (const j of this.joints) {
      const pj = j.bone.parent ? this.jointByBone.get(j.bone.parent.name) : undefined
      if (pj) j.parentSwing.copy(pj.swing)
      else j.parentSwing.set(0, 0, 0)
    }

    for (let s = 0; s < SUB; s++) {
      const isLast = s === SUB - 1

      for (const j of this.joints) {
        // A designated preview joint can bend around its authored single key.
        // The body constraints still treat it as animated.
        const preview = previewSecondaryMotion ? this.previewRotations.get(j.bone.name) : undefined
        if (this.animated.has(j.bone.name) && !preview) continue
        const base = preview ?? j.restQ
        const parent = j.bone.parent
        if (!parent) continue
        _parentQ.setFromRotationMatrix(parent.matrixWorld)

        if (!j.init) {
          j.prevParentWorldQ.copy(_parentQ)
          j.swing.set(0, 0, 0)
          j.vel.set(0, 0, 0)
          j.init = true
          continue
        }

        // 父骨的世界旋转增量只在第一个子步采样一次（父骨在本帧内不再变）
        if (s === 0) {
          _dq.copy(_parentQ).multiply(_parentInv.copy(j.prevParentWorldQ).invert())
          j.prevParentWorldQ.copy(_parentQ)
          const w = Math.min(1, Math.abs(_dq.w))
          const ang = 2 * Math.acos(w)
          if (ang > 1e-6) {
            const sn = Math.sqrt(Math.max(1e-9, 1 - w * w))
            const sign = _dq.w < 0 ? -1 : 1
            _omega.set((_dq.x / sn) * sign, (_dq.y / sn) * sign, (_dq.z / sn) * sign)
              .multiplyScalar(ang / total)
          } else {
            _omega.set(0, 0, 0)
          }
          // 角速度低通：mot 的关键帧是「自适应稀疏」的（Hip 87 帧 / 302 帧总长，
          // 间隔 1~7 帧；Head 53 帧，间隔 1~23 帧），配上 glTF 的 LINEAR 插值后，
          // 速度会在每个关键帧处突变。直接拿原始 omega 驱动，swing 会跟着抖。
          j.omegaSmooth.lerp(_omega, omegaAlpha)
        }

        // 摆动轴转到世界空间
        _axis.copy(j.bendAxisLocal).applyQuaternion(_modelQ)
        const proj = j.omegaSmooth.dot(_axis)

        // 目标 = 反向滞后（父骨往哪转，骨骼就往反方向甩）
        // lag 由 chainSettings.motionForce 换算。
        // 多子步启用后，惯性可以靠子步传播，不必再靠 lag 加大耦合；
        // 但 lag 仍保留，因为它同时承担「物理链相对父骨的初始偏置」。
        _target.copy(_axis).multiplyScalar(-proj * j.lag * strength)
        // 淡入期间不采速度，但同一毛发链始终按父空间写回，避免切换旋转顺序。
        const pivot = this.previewRoots.get(j)
        const fur = previewSecondaryMotion && pivot?.fur
        if (pivot) _target.add(pivot.drag)

        // 链内惯性传播：子节点继承父节点摆动的 prop 倍。
        // 这是「惯性在链上传递」的实现 —— 父节点被甩动后，子节点跟着动，
        // 而不是各自独立响应父骨旋转。
        // 投影到自己的摆动轴，保证只沿铰链方向摆。
        if (j.parentSwing.lengthSq() > 1e-12) {
          const pproj = j.parentSwing.dot(_axis)
          _target.addScaledVector(_axis, pproj * j.prop)
        }

        // 重力：把世界"向下"投影到摆动轴上，让鳍/毛自然下垂。
        // gravityY 实测 -30（比官方所有人形预设的 -9.8~-14 都重，符合大型怪物）。
        // GRAVITY_SCALE 把 -30 映射成约 7° 的静态下垂角。
        if (j.gravityY !== 0) {
          _boneDir.copy(j.boneDirLocal).applyQuaternion(_parentQ).applyQuaternion(base).normalize()
          _gravAxis.crossVectors(_boneDir, WORLD_DOWN)
          const len = _gravAxis.length()
          if (len > 1e-4) {
            _gravAxis.divideScalar(len)
            const align = _gravAxis.dot(_axis)
            const sag = Math.abs(j.gravityY) * 0.01 * poseStrength
            if (Math.abs(align) > 1e-3) {
              _target.addScaledVector(_axis, sag * (align > 0 ? 1 : -1))
            }
          }
        }

        const lim = fur ? Math.min(j.limit * poseStrength, FUR_PREVIEW_LIMIT * strength) : j.limit * poseStrength
        const targetLimit = fur ? lim : j.limit
        if (_target.length() > targetLimit) _target.setLength(targetLimit)

        // 二阶跟随
        _acc.copy(_target).sub(j.swing).multiplyScalar(fur ? FUR_PREVIEW_K : j.springForce)
        _acc.addScaledVector(j.vel, fur ? -FUR_PREVIEW_DAMP : -j.damp)
        // 二次阻尼（2026-11-24）：a -= secondDamp · |v| · v。
        // 与上面线性阻尼并联：慢速时几乎无感，快速甩动时迅速吸收能量。
        const _sp = j.vel.length()
        if (_sp > 1e-6) _acc.addScaledVector(j.vel, -j.secondDamp * _sp)
        j.vel.addScaledVector(_acc, step)
        if (j.vel.length() > MAX_VEL) j.vel.setLength(MAX_VEL)
        // 弹簧限速（chainSettings.springMaxVelocity，0 = 不限；082 为 0 所以不生效）
        if (j.springMaxVelocity > 0) {
          const vm = j.vel.length()
          if (vm > j.springMaxVelocity) j.vel.setLength(j.springMaxVelocity)
        }
        // 弹簧限率（chainSettings.springLimitRate，0 = 不限制）：按比例限制本步 swing 增量，
        // 抑制「弹簧力过大时的过冲反弹」。082 仅 id=1 有 0.08，影响很小。
        if (j.springLimitRate > 0) {
          const maxStep = j.limit * j.springLimitRate
          const dl = j.vel.length() * step
          if (dl > maxStep && dl > 1e-9) j.vel.multiplyScalar(maxStep / dl)
        }
        j.swing.addScaledVector(j.vel, step)

        if (j.swing.length() > lim) j.swing.setLength(lim)
        if (fur && strength <= 1e-4) j.vel.set(0, 0, 0)

        // 写回只在最后一个子步做一次（中间步的 swing 不需要落到骨骼上）
        if (isLast) {
          if (strength > 1e-4 && j.swing.lengthSq() > 1e-12) {
            const a = j.swing.length()
            _axis.copy(j.swing).divideScalar(a)
            _swingQ.setFromAxisAngle(_axis, a)
            _parentInv.copy(_parentQ).invert()
            _localStep.copy(_parentInv).multiply(_swingQ).multiply(_parentQ)
            // 链根随动按父骨空间施加，保留附属骨自身的初始朝向。
            if (pivot) j.bone.quaternion.copy(base).premultiply(_localStep)
            else j.bone.quaternion.copy(base).multiply(_localStep)
            if (preview) this.previewApplied.add(j)
          } else {
            j.bone.quaternion.copy(base)
          }
        }
      }
    }

    // 地面碰撞：把「毛发/鳍/尾巴下探到地下」的骨骼绕水平轴抬起来。
    // 必须在物理写回之后（否则会被 swing 覆盖），每帧一次。
    this.applyGroundCollision()

    // 碰撞检测（报告穿插对数，供诊断）。
    // 纯诊断、不参与求解：默认降频到每 30 帧算一次（O(n²) 不必每帧），
    // 中间帧沿用上次结果；`setCollisionCheckInterval(0)` 可恢复每帧计算做对比。
    if (this.collisionCheckInterval <= 0
      || this.collisionFrame % this.collisionCheckInterval === 0) {
      this.collisionReport = this.detectCollisions()
    }
    this.collisionFrame++
  }

  /**
   * 地面碰撞（移植自 `spring-bone.ts` 的 applyGroundCollision）。
   *
   * 动机：待机时毛发/鳍/尾巴在 mot 里是垂到地下的（实测蒙皮最低点 -0.10m），
   * 游戏靠 chain2 的碰撞在运行时托住；工坊之前用的 ChainPhysics 完全没有地面约束，
   * 所以「后足/尾部区域陷进地下」其实是**毛发穿地**（脚踝本身在 0.16 以上）。
   *
   * 做法：对每个关节取「本节骨骼头 → 子骨骼头」，若子端 Y < groundY + drop，
   * 绕 `d × Y`（水平轴）旋转，把子端抬到地面以上；不参与弹簧积分。
   */
  private applyGroundCollision(): void {
    if (this.strength <= 1e-4 || !this.groundEnabled || this.groundStrength <= 1e-4) return
    const ground = this.groundY
    for (const j of this.joints) {
      const need = Math.max(j.drop, j.radius, 0.01)
      const minY = ground + need
      j.bone.updateWorldMatrix(true, false)
      _gP.setFromMatrixPosition(j.bone.matrixWorld)
      if (_gP.y >= minY) continue
      const parent = j.bone.parent
      if (!parent) continue
      // 只旋转「父骨也在物理链里」的关节。
      // 链根（父是 Head/Chest 这类动画骨骼）不能转 —— 转 Head 会把下巴/胡须整体压下去
      // （实测 R_Jaw1_01 从 -0.12 变成 -0.34，比不做还糟）。
      if (!this.jointByBone.has(parent.name)) continue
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
      _gAxis.set(-_gD.z, 0, _gD.x)
      if (_gAxis.lengthSq() < 1e-10) continue
      _gAxis.normalize()
      _gRc.setFromAxisAngle(_gAxis, delta)
      const pp = parent.parent
      if (!pp) continue
      pp.updateWorldMatrix(true, false)
      _gWpp.setFromRotationMatrix(pp.matrixWorld)
      _gLocal.copy(_gWpp).invert().multiply(_gRc).multiply(_gWpp)
      parent.quaternion.premultiply(_gLocal)
      parent.updateWorldMatrix(false, true)
    }
  }

  debugState(): { name: string; swingDeg: number; vel: number }[] {
    return this.joints.map((j) => ({
      name: j.bone.name,
      swingDeg: (j.swing.length() * 180) / Math.PI,
      vel: j.vel.length(),
    }))
  }
}
