/**
 * 通用四足 IK（2026-11-17 从 motion.ts 抽出）。
 *
 * 职责：
 *   1. 从骨架里**自动发现**腿链（不依赖模型命名：082 两节、150/156 三节、078 四节）；
 *   2. 每帧按「本动作学到的脚踝贴地高度」把脚拉回地面（钉地/防穿地/渐进修正/脚趾兜底）；
 *   3. 待机时锁住水平位置（对应游戏 FootLockMode 的 foot lock）。
 *
 * 抽成独立模块供 motion.ts 复用；抽出时逐行搬运，不改算法。
 *
 * 用 three 的 CCDIKSolver 不行：它要求 target/effector 是 skeleton.bones 的索引，
 * 而这里的 target 是运行时新建的 Object3D，传进去会在构造时 `_valid()` 里抛 TypeError。
 */

import * as THREE from 'three'

// 脚掌贴地用的临时四元数（避免每帧分配）
const _qFoot = new THREE.Quaternion()
const _qWant = new THREE.Quaternion()
const _qParent = new THREE.Quaternion()
const _qR = new THREE.Quaternion()
const _vDown = new THREE.Vector3(0, -1, 0)
/** 2.4：每帧的目标脚底法线（= 地面法线取反；平地时等于 _vDown） */
const _vTargetDown = new THREE.Vector3(0, -1, 0)
const _vUp = new THREE.Vector3(0, 1, 0)
const _vNormal = new THREE.Vector3()
const _vAxis = new THREE.Vector3()
/** 脚底蒙皮采样用的临时向量（每帧复用，避免分配） */
const _vFoot = new THREE.Vector3()
// P0-2/P0-3 旋转限幅/锁轴用的临时四元数
const _qNow = new THREE.Quaternion()
const _qAnim = new THREE.Quaternion()
const _qIdentity = new THREE.Quaternion()
const _qRestInv = new THREE.Quaternion()
const _qDelta = new THREE.Quaternion()
const _qTwist = new THREE.Quaternion()
const _qTwistInv = new THREE.Quaternion()
const _qFix = new THREE.Quaternion()
const _qAxisRot = new THREE.Quaternion()
const _qTarget = new THREE.Quaternion()
/** 脚底候选顶点：一条链的脚部骨骼（Foot0 及趾骨）主导的蒙皮顶点 */
export interface FootVert {
  mesh: THREE.SkinnedMesh
  index: number
  /**
   * 脚底前后/左右分组位掩码（rest 姿态按「脚掌前向/身体左右」投影分 30% 分位）：
   * 1 = 前（趾侧）、2 = 后（踵侧）、4 = 左、8 = 右。
   * P0-2 用四组最低点拟合脚底平面，代替「rest 单点法线」——脚底凹凸时更准。
   */
  sides: number
}
/**
 * 「脚部骨骼」命名：Foot0/Hand0/Palm0 及其趾骨（Foot1/Foot2/Toe…）。
 * 排除 IK 接触点、物理骨、毛发链（*_CH_*）—— 它们可能挂在脚骨子树下，
 * 但不是脚底皮肤，算进来会把脚底最低点带偏（实测 082 从 1572 涨到 7205 个顶点）。
 */
const FOOT_BONE_RE = /^[LR]_(?:[A-Za-z0-9]+_)?(?:Foot|Hand|Palm|Toe)\d+$/

export interface LegIKOptions {
  /** 是否用游戏接触点骨骼（`*_Foot_IK`）当目标。语义未确认，默认 false */
  useContact?: boolean
  /** 单步旋转上限（弧度） */
  maxStep?: number
  /** CCD 迭代次数 */
  iterations?: number
  /** 着地判定容差（米） */
  landTol?: number
  /** 目标 Y 的渐进收敛速率（每秒） */
  applyRate?: number
  /**
   * **禁用 IK 的动作名**（2026-11-24）。
   *
   * 有些动作的脚本来就该「陷进地面」或「肢体交叉搭起」，是动画设计意图，
   * 拉回地面会让动作怪异（用户实测：em0082_01_015_Loop / 03_049_Loop 该陷地、
   * 04_121_Loop 是肢体交叉）。这类只能由人标记 —— 语义意图机器判断不了。
   *
   * 来源优先级：glTF `scenes[0].extras.legIK.ikOffClips` > 代码常量。
   */
  ikOffClips?: string[]
}

export interface LegIKChain {
  /**
   * 参与 CCD 的关节，**从根到末端**（不含 effector）。
   * 链长随模型变化：082 两节 [LegU0, LegL0]；150/156 三节 [LegU0, LegU1, LegL0]；
   * 078 后腿四节 [LegU0, LegU1, LegL0, LegL1]。
   */
  joints: THREE.Bone[]
  /** 这条链是后腿还是前肢（决定锁 X/Z 的策略：前肢链短，锁死会拧肩/肘） */
  kind: 'hind' | 'fore'
  /** 脚掌 / 手掌（effector，链末端） */
  effector: THREE.Bone
  /** 目标点（root 的子级，每帧更新） */
  target: THREE.Object3D
  /** 脚趾/趾骨（effector 的第一根子骨，防穿地兜底用） */
  toe: THREE.Bone | null
  /** 游戏自带的 IK 接触点骨骼；旧产物没有 → null */
  contact: THREE.Object3D | null
  /** 绑定姿势下 effector 比接触点高多少（米）；目标 Y = 接触点 Y + lift */
  lift: number
  /** 这一帧 IK 之前（纯动画姿势）的脚掌世界 Y */
  rawY: number
  /** 这一帧 IK 之后（解算结果）的脚掌世界 Y */
  solvedY: number
  /** 这一帧 IK 累计施加的角度（度），诊断用 */
  appliedDeg: number
  /** 脚锁原位时记录的水平位置（null = 还没锁定） */
  lockX: number | null
  lockZ: number | null
  /** 上一帧的动画脚高（预留：当前着地判定用高度不用速度） */
  prevRawY: number | null
  /** 平滑后的目标 Y（模拟游戏 ApplyRate/TimeDecay 的渐进修正，而不是瞬移） */
  smoothY: number | null
  /** 本帧是否判定为「着地」（对应游戏 FootLockMode.Auto 的近似） */
  grounded: boolean
  /**
   * 后腿是否处于「被钉地拉下」状态（2026-11-24）。
   *
   * 用途：hindFloating 的阈值需要**滞后** —— 否则 rawY 在 groundY+0.12 附近波动时
   * 判定在 true/false 间反复切换，targetY 在「拉到 groundY」与「只防穿地」之间跳变，
   * 实测二阶差分最大 0.065 m（后腿抽动）。
   * 已钉地时用 0.16 才解除，未钉地时用 0.12 才进入。
   */
  grounding: boolean
  /**
   * 本动作的「脚踝贴地高度」——运行时自适应（本 clip 内该脚踝出现过的最低世界 Y）。
   * 换动作时置 null 重新学习；学习到之前用当帧 rawY 兜底。
   */
  groundY: number | null
  /** 绑定姿势（rest）下的脚踝世界 Y：只作诊断参考 */
  restGroundY: number
  /**
   * rest 时「脚底法线」在脚掌骨骼局部空间的方向。
   * 脚掌贴地 = 把这条法线对齐到世界 -Y（脚底水平）。
   * 比「对齐 rest 相对 Hip 的旋转」准确：后者会让脚掌随身体倾斜，看起来还是在转。
   */
  restFootNormal: THREE.Vector3
  /** rest 时脚掌（effector）的世界四元数；脚旋转限幅（P0-2）的「rest 朝向基准」 */
  restWorldQ: THREE.Quaternion

  // ── P0-1 脚底贴地闭环（2026-11-19）──────────────────────────────
  /** 这条链的脚底候选蒙皮顶点（主导骨骼 = Foot0 及其趾骨的顶点） */
  footVerts: FootVert[]
  /** rest 姿态下该脚「脚底蒙皮最低点」世界 Y（标定/诊断） */
  footBottomRestY: number | null
  /** rest 姿态下脚趾（effector 第一子骨）世界 Y（标定/诊断） */
  toeRestY: number | null
  /**
   * 「脚底贴地时 toe 应处的高度」= toeRestY - footBottomRestY（诊断用）。
   * 注意：082 实测 rest 脚掌角度与动画姿态差很多，这个近似有 10cm+ 系统误差，
   * 所以**闭环实际用脚底蒙皮采样**（footBottomY），toeTarget 只作参考。
   */
  toeTarget: number | null
  /** 最近一次（解算后）采样到的脚底蒙皮最低世界 Y；null = 还没采样 */
  footBottomY: number | null
  /** 最近一次脚底误差 footBottomY - 0（米，正=悬空、负=穿地，诊断） */
  footErr: number
  /** 脚底闭环累积的脚踝目标高度修正（米，负=往下压）；只在钉地时累积 */
  footCorrect: number
  /** 当前脚所在位置的地面高度（A5 射线地形；无地形回调时 = footTargetY） */
  groundLevel: number
  /** 当前脚处地面法线（2.4；默认 +Y，工坊有地形时由射线面法线提供） */
  groundNormal: THREE.Vector3
  /** Auto 脚锁诊断：脚踝世界速度（2.3） */
  footVelY: number
  footVelXZ: number
  /** 上一帧脚踝世界位置（Auto 脚锁用；null = 首帧） */
  prevFootWorld: THREE.Vector3 | null

  // ── P0-2 脚底四点接触（2026-11-19 晚，对应游戏 ToeContact*/ToeHeight）──
  /** 脚底「前（趾侧）/后（踵侧）」两组的最低点世界 Y；null = 还没采样 */
  toeBottomY: number | null
  heelBottomY: number | null
  /** 脚底「左/右」两组的最低点世界 Y */
  leftBottomY: number | null
  rightBottomY: number | null
  /** 上述四组最低点的世界坐标（P0-2 用它拟合脚底平面法线） */
  toePoint: THREE.Vector3
  heelPoint: THREE.Vector3
  leftPoint: THREE.Vector3
  rightPoint: THREE.Vector3

  // ── P0-2/P0-3 脚旋转限幅与锁旋转轴（2026-11-19）──────────────
  /** 当前脚底法线倾角分解到「前后俯仰」分量（度，P0-2 诊断；=0 表示脚掌完全水平） */
  rotPitchDeg: number
  /** 当前脚底法线倾角分解到「左右侧倾」分量（度，P0-2 诊断） */
  rotRollDeg: number
  /**
   * P0-2 累积的脚踝朝向修正（世界空间四元数）。
   * 动画每帧会重写脚踝局部旋转，所以「渐进夹回」必须把修正量存在这里、每帧重新叠加，
   * 否则每帧只削掉一点、下一帧又回到动画姿势（等于没限幅）。
   */
  rotFix: THREE.Quaternion
  /** 锁脚时记录的世界四元数基准（P0-3 锁旋转轴用）；null = 还没锁 */
  lockQ: THREE.Quaternion | null
}

/**
 * 脚踝摆动量（度）：从 clip 的脚踝旋转轨道估算。
 *
 * 站立待机脚几乎不动（实测 082：22~29°），行走 87~92°，扑击 60~97°。
 * 用途：自动决定「钉地/锁脚」是否启用 —— 脚摆动大的动作钉地会把抬脚压平。
 */
export function measureFootSwing(clip: THREE.AnimationClip, boneNames: string[]): number {
  const feet = new Set(boneNames)
  let maxAng = 0
  for (const tr of clip.tracks) {
    if (!tr.name.endsWith('.quaternion')) continue
    const bone = tr.name.slice(0, -'.quaternion'.length).split('|').pop() ?? ''
    if (!feet.has(bone)) continue
    const v = tr.values
    if (v.length < 8) continue
    const q0x = v[0]
    const q0y = v[1]
    const q0z = v[2]
    const q0w = v[3]
    for (let i = 4; i + 3 < v.length; i += 4) {
      const dot = Math.abs(q0x * v[i] + q0y * v[i + 1] + q0z * v[i + 2] + q0w * v[i + 3])
      const ang = 2 * Math.acos(Math.min(1, dot))
      if (ang > maxAng) maxAng = ang
    }
  }
  return (maxAng * 180) / Math.PI
}

/** `LegIK.report()` 的返回结构（工坊调试接口用） */export interface LegIKReport {
  enabled: boolean
  on: boolean
  contactChains: number
  /** Cog 状态（A4）：开关 + 当前偏移（米） */
  cog: { on: boolean; offset: number }
  chains: Array<{
    foot: string
    kind: 'hind' | 'fore'
    contact: string | null
    lift: number
    groundY: number | null
    restGroundY: number
    rawY: number
    solvedY: number
    targetWorldY: number
    appliedDeg: number
    grounded: boolean
    /** P0-1：脚底蒙皮最低点（最近一次采样）与标定量 */
    footBottomY: number | null
    footBottomRestY: number | null
    toeTarget: number | null
    footErr: number
    footCorrect: number
    /** A5：脚所在位置的地面高度（射线地形；无地形时 0） */
    groundLevel: number
    /** P0-2：当前脚踝相对 rest 的 pitch/roll（度） */
    rotPitchDeg: number
    rotRollDeg: number
    /** P0-2：脚底前（趾侧）/后（踵侧）/左/右四组最低点（米，验证两点都落地） */
    toeBottomY: number | null
    heelBottomY: number | null
    leftBottomY: number | null
    rightBottomY: number | null
  }>
}

export class LegIK {
  readonly chains: LegIKChain[] = []
  readonly ends: string[]
  readonly contactChains: number
  /** IK 总开关（A/B 对比用；关闭时仍刷新 rawY/solvedY） */
  enabled = true
  /**
   * 当前播放的动画名（2026-11-24 加，由 motion.ts 在切动作时设置）。
   * 用于按动作禁用 IK —— 见 ikOffClips。
   */
  currentClip = ''
  /** 禁用 IK 的动作名集合（语义上不该贴地的动作） */
  ikOffClips = new Set<string>()
  /** 当前动作是否被禁用 IK（供 HUD 显示） */
  get clipIkOff(): boolean {
    return this.currentClip !== '' && this.ikOffClips.has(this.currentClip)
  }
  /** 钉地：把浮空/蜷着的腿拉到贴地高度（代价是抬脚被压平） */
  groundLock = true
  /** 脚锁原位：钉地时把脚的水平位置锁住 */
  footLock = false
  /**
   * 锁脚生效所需的「脚踝水平速度」上限（米/秒，2026-11-24）。
   *
   * 为什么需要：之前 `footLock` 是纯模式开关 —— 只要开着，`grounded` 为真就锁死 X/Z。
   * 而 `grounded` 在非 Auto 模式下只看「脚踝接近贴地高度」，行走时脚一直在低处，
   * 于是**行走动画的脚被钉在原地**（用户实测 em0082_00_055_Loop 四足被锁）。
   *
   * 现在额外要求「脚踝水平速度 < 这个阈值」才锁：
   *   待机（脚不动）→ 速度≈0 → 锁 ✅
   *   行走/奔跑（脚步频摆动）→ 速度 1~3 m/s → 不锁 ✅
   */
  footLockVelTol = 0.5
  /**
   * 锁脚是否也锁前腿（默认只锁后腿）。
   * 前腿链短（肩→肘→腕），锁 X/Z 容易把肩/肘拧起来；但用户反馈「四足都在漂移」，
   * 所以做成开关，让用户对比「只锁后腿」和「四足都锁」。
   */
  lockAllFeet = false
  /**
   * IK 目标高度偏移（米，2026-11-17 用户要求）：
   * 负值把脚往下压（脚底贴地），正值抬起。工坊滑杆实时调，
   * 用来量出「该模型脚底真正贴地时的脚踝高度」。
   * 只加在 targetY 上，不影响 groundY 的学习值（学习仍用动画原值）。
   */
  groundOffset = 0
  /** 脚掌贴地（只在 groundLock 时生效）：把脚掌世界朝向固定回 rest 的相对朝向 */
  alignFoot = false
  /**
   * **脚趾两点接触**（2026-11-25，默认关闭，需实机验证后再开）。
   *
   * 现状：`alignFoot` 把脚掌整体对齐世界 -Y（平行地面）→ 只有一处贴地，
   * 脚趾或脚跟另一头会翘/穿。
   *
   * 两点接触：用「趾侧最低点」和「踵侧最低点」的高度差算俯仰角，让两点都接近地面。
   * ⚠ 不要用「四点拟合平面」——2026-11-19 试过，脚爪凹凸时四组最低点常挤在趾尖，
   * 拟合出的法线噪声大（082 倾角 28°、156 悬空 8cm），已回退。只取趾/踵两点更稳。
   */
  toeContact = false
  /**
   * 两点接触的渐进收敛速率（每秒，2026-11-25）。
   *
   * 必须渐进：`applyToeContact` 旋转脚掌会**改变**趾/踵高度，而下一帧的采样值读的是
   * 旋转后的结果 —— 如果每帧都「全量修正」，就形成正反馈环 → **极快抖动**
   * （实机复现）。这里每帧只应用 `dt × rate` 比例的修正，让误差单调收敛。
   *
   * 2026-11-26：试过提到 60（激进），离线对比反而过冲变差，已回退到 20。
   * 20 的效果：gap 减小 33~50%，是实测较优点。
   */
  toeContactRate = 20
  /**
   * 是否学习 groundY。切动作后的 fadeIn 期间动画权重从 0 渐变到 1，
   * 前几帧骨骼接近 rest（脚踝 0.19），若此时学习会把 groundY 锁死在 rest 值，
   * 之后 IK 就把脚一路拉到地下（实测 HUD g=0.20，s=0.29 后足陷地）。
   * 所以由调用方在 fade 结束后再打开学习。
   */
  learning = true
  /**
   * Cog（吸髋，A4，2026-11-17）：按四脚整体的「浮空/穿地」上下调整 Hip，
   * **不参与 IK 循环**——只在 IK 之前平移髋部，脚目标与锁脚仍由各自逻辑决定。
   *
   * 对应游戏 `IkLegSpine` 的 AdjustCogRate / CogLimitAngle / CenterRX/RZAdjustRate。
   * 默认关闭：需要目视确认「待机不振荡」后再打开（e07b048 的教训是 Cog 与 IK 强耦合会抖）。
   */
  cogEnabled = false
  /** Cog 收敛速率（每秒）与最大偏移（米） */
  cogRate = 6
  cogLimit = 0.12

  // ── P0-1 脚底贴地闭环参数（2026-11-19）──────────────────────────
  /**
   * 脚底闭环开关：把 IK 反馈对象从「脚踝」换成「脚底蒙皮最低点」，
   * 只调 targetY、不动脚掌朝向（方案 2026-11-19 的核心）。
   * 只在 groundLock 时生效（行走不压平）。
   */
  /**
   * 脚底贴地闭环（P0-1）开关。
   *
   * **2026-11-24 默认改为 false**：游戏 `get_FootPosCtrl = 0` —— 它根本不控制脚位置，
   * 脚完全跟随动画（所以有些动作「该陷地」就真的陷地）。我们额外做的贴地闭环
   * 会把这些动作的脚硬拉回地面，表现为「动作怪异」；静止段还会因闭环累积/释放而抽动。
   *
   * 需要贴地的场合（站立待机展示）由工坊 UI 勾选开启。
   */
  footFix = false
  /** 脚底误差每帧的利用比例（P 增益；1 = 全量利用误差，单帧上限防振荡） */
  footGain = 1
  /**
   * 脚底闭环收敛速率（每秒）：一阶低通，20/s ≈ 每帧用掉 33% 误差。
   * 实测 8/s 时 150 有 7 帧瞬态穿地 3cm；20/s 时四脚全部落在 [-0.02, +0.03]。
   */
  footRate = 20
  /** 单帧脚底修正上限（米），防振荡（e07b048 教训） */
  footMaxStep = 0.05
  /** 脚底闭环累积修正的上下限（米）：防 IK 目标不可达时无限累积。
   *  150 实测需要 ~0.49m（腿伸直时脚掌下垂，脚踝要抬到「脚长」高度脚底才贴地），
   *  留一点余量避免在边界上抖动。 */
  footLimit = 0.6
  /** 脚底闭环的目标高度（米）：无地形回调时的默认地面（P0-1） */
  footTargetY = 0
  /**
   * 地形高度回调（A5 射线地形，2026-11-19）：
   * 给定世界 XZ，返回该处地面高度。工坊会传入「向地面 mesh 打射线」的实现；
   * 不设置时用 `footTargetY`（默认 0）。每帧每脚调用一次（回调内部应做降采样/缓存）。
   */
  groundHeightAt: ((x: number, z: number) => number) | null = null
  /**
   * Auto 脚锁判定（2.3，2026-11-20）：用脚踝世界速度判定 grounded，替代
   * 「rawY 接近学习值」的启发式。只适合**有根运动**的播放（角色行走时），
   * 工坊默认关闭（原地动画没有根运动，速度判定会让行走动画的脚被锁在原地）。
   */
  autoFootLock = false
  setAutoFootLock(on: boolean): void {
    this.autoFootLock = !!on
  }
  /**
   * 地形法线回调（2.4，2026-11-20）：给定世界 XZ 返回该处地面法线（向上）。
   * 不设置时目标法线 = 世界 +Y（与 P0-2 原行为完全一致）；设置后斜坡上的脚掌
   * 会贴合坡面（P0-2 的「脚底法线绝对倾角」以地面法线为基准，而不是死贴水平）。
   */
  groundNormalAt: ((x: number, z: number) => THREE.Vector3 | null) | null = null

  // ── P0-2 脚掌水平限幅参数（2026-11-19）──────────────────────────
  /**
   * 脚掌水平限幅开关：钉地时把「脚底法线相对世界 -Y 的绝对倾角」渐进夹回。
   * 注意不是「相对 rest 的偏转」——082/150 的 rest 脚掌本身前倾很多，相对 rest
   * 限幅 15° 时绝对倾角仍有 25~34°（脚掌立起来、后踵抬起）。
   *
   * 默认 5°/速率 4：082 实测脚底倾角从 25~29° 降到 6~7°（脚底仍贴地，-0.010）；
   * 150（蹄型长脚）在 footLimit=0.6 下 5/8/10° 全部通过；156 本来就平。
   * 速率 4/s 是为了让脚底闭环（P0-1）有时间跟随转脚掌带来的脚底变化。
   *
   * 说明（对照游戏 2026-11-19 解析）：游戏的「角度」本身是全局单值
   * `FootPitchLimit/FootRollLimit`（不是逐脚数组），逐脚的是接触点/法线
   * （`ContactPos(i)/ContactNormal(i)`）、求解参数（`FootCalcArgs(i)` 的
   * TargetPos/ApplyRate/BaseRot/ToeRot）与前后腿两套 Fore / Back 参数。
   * 所以这里保留全局限幅，同时提供前/后腿覆盖 + 每脚独立累积的 rotFix。
   */
  rotLimitEnabled = true
  /** 脚底倾角分解到「前后俯仰」分量的限幅（度） */
  footPitchLimit = 5
  /** 脚底倾角分解到「左右侧倾」分量的限幅（度） */
  footRollLimit = 5
  /**
   * 前腿/后腿各自的限幅覆盖（null = 用上面的全局值）。
   * 对应游戏 `IkLegSpine` 的属性分组：`Fore*` 一套、`Back*` 一套（前腿/后腿分开参数）。
   * 例如前腿较短的模型可给前腿更小/更大的限幅；默认不区分。
   */
  foreFootPitchLimit: number | null = null
  foreFootRollLimit: number | null = null
  hindFootPitchLimit: number | null = null
  hindFootRollLimit: number | null = null
  /** 限幅渐进速率（每秒），不是硬夹；转太快会让 P0-1 闭环追不上（150 会瞬态穿地） */
  rotLimitRate = 4

  // ── P0-3 锁旋转轴参数（2026-11-19）────────────────────────────
  /**
   * 锁脚时额外锁的旋转轴（对应游戏 FootLockRotOption）：
   * none = 只锁位置（现状）；x/y/z = 锁位置 + 该世界轴旋转。
   */
  lockRotOption: 'none' | 'x' | 'y' | 'z' = 'none'

  /** 所有唯一 skeleton（脚底蒙皮采样前要 update 一次，保证骨矩阵有效） */
  private footSkeletons: THREE.Skeleton[] = []
  /**
   * 身体「左右轴 / 前后轴」（水平化后的世界方向）：
   * pitch = 绕 bodyRight 的俯仰，roll = 绕 bodyForward 的侧倾。
   * 用 Hip 的世界朝向推导（换模型/模型转向后语义不变），没有 Hip 时退回世界 X/Z。
   */
  private readonly bodyRight = new THREE.Vector3(1, 0, 0)
  private readonly bodyForward = new THREE.Vector3(0, 0, 1)
  private cogOffset = 0
  private cogEndY: number | null = null
  private hip: THREE.Bone | null = null

  private readonly root: THREE.Object3D
  private readonly useContact: boolean
  private readonly maxStep: number
  private readonly iterations: number
  private readonly landTol: number
  private readonly applyRate: number

  private constructor(root: THREE.Object3D, opts: LegIKOptions) {
    this.root = root
    this.useContact = opts.useContact ?? false
    this.maxStep = opts.maxStep ?? 0.5
    this.iterations = opts.iterations ?? 8
    // 着地判定容差：待机动画里脚踝本身会上下波动 ~0.2m（082 实测脚底 Y 范围 0.22），
    // 0.18 会让一部分帧判成「离地」→ 脚底闭环不修正 → 脚悬空/穿地波动。
    this.landTol = opts.landTol ?? 0.3
    this.applyRate = opts.applyRate ?? 12
    // Cog 要平移髋部；名字固定叫 Hip（Wilds 的骨架根）
    // 注意：必须在 discover() 之前查好 —— discover 里要用 hip 记录「脚掌相对 Hip 的 rest 旋转」
    const sk = (root.getObjectByProperty('isSkinnedMesh', true) as THREE.SkinnedMesh)
    this.hip = (sk.skeleton.bones.find((b) => b.name === 'Hip') ?? null)
    const found = this.discover()
    this.chains = found
    this.ends = found.map((c) => c.effector.name)
    this.contactChains = found.filter((c) => c.contact).length
    // P0-1：标定脚底（候选蒙皮顶点 + rest 脚底最低点），必须在链发现之后
    this.calibrateFeet()
    // 逐模型参数覆盖（可选）：glTF `scenes[0].extras.legIK`
    this.applyExtras()
  }

  /**
   * 从 `root.userData.legIK`（glTF scene extras）覆盖默认参数。
   * 模型转换时可以把逐模型调好的参数写进 glb，工坊加载即生效；
   * 没写就用类默认值（三模型已通用，通常不需要）。
   */
  private applyExtras(): void {
    const ext = (this.root.userData as { legIK?: Record<string, unknown> } | undefined)?.legIK
    if (!ext || typeof ext !== 'object') return
    const num = (v: unknown, d: number): number =>
      (typeof v === 'number' && Number.isFinite(v) ? v : d)
    const nullable = (v: unknown, cur: number | null): number | null =>
      (typeof v === 'number' && Number.isFinite(v) ? v : cur)
    const bool = (v: unknown, d: boolean): boolean => (typeof v === 'boolean' ? v : d)
    this.footFix = bool(ext.footFix, this.footFix)
    this.footGain = num(ext.footGain, this.footGain)
    this.footRate = num(ext.footRate, this.footRate)
    this.footMaxStep = num(ext.footMaxStep, this.footMaxStep)
    this.footLimit = num(ext.footLimit, this.footLimit)
    this.rotLimitEnabled = bool(ext.rotLimitEnabled, this.rotLimitEnabled)
    this.footPitchLimit = num(ext.footPitchLimit, this.footPitchLimit)
    this.footRollLimit = num(ext.footRollLimit, this.footRollLimit)
    this.rotLimitRate = num(ext.rotLimitRate, this.rotLimitRate)
    this.foreFootPitchLimit = nullable(ext.foreFootPitchLimit, this.foreFootPitchLimit)
    this.foreFootRollLimit = nullable(ext.foreFootRollLimit, this.foreFootRollLimit)
    this.hindFootPitchLimit = nullable(ext.hindFootPitchLimit, this.hindFootPitchLimit)
    this.hindFootRollLimit = nullable(ext.hindFootRollLimit, this.hindFootRollLimit)
    const lr = ext.lockRotOption
    if (lr === 'none' || lr === 'x' || lr === 'y' || lr === 'z') this.lockRotOption = lr
    // 2026-11-24：按动作禁用 IK（语义上该陷地/肢体交叉的动作）
    if (Array.isArray(ext.ikOffClips)) {
      for (const n of ext.ikOffClips) if (typeof n === 'string' && n) this.ikOffClips.add(n)
    }
    console.log('[leg-ik] 已应用 glb extras.legIK:', JSON.stringify(ext),
      this.ikOffClips.size ? `ikOffClips=${this.ikOffClips.size} 个` : '')
  }

  /**
   * 设置当前动作名（motion.ts 切动作时调用）。
   * 若该动作在 ikOffClips 里，update() 会完全跳过 IK —— 让动画保持原样。
   */
  setClipName(name: string): void {
    this.currentClip = name || ''
  }

  /** 手动增删「禁用 IK 的动作」（工坊调试用） */
  setIkOff(name: string, off: boolean): void {
    if (!name) return
    if (off) this.ikOffClips.add(name)
    else this.ikOffClips.delete(name)
  }

  /** 初始化失败（没有 SkinnedMesh / 没有腿链）时返回 null */
  static create(root: THREE.Object3D, opts: LegIKOptions = {}): LegIK | null {
    const skinned = root.getObjectByProperty('isSkinnedMesh', true) as
      THREE.SkinnedMesh | undefined
    if (!skinned || !skinned.skeleton || !skinned.skeleton.bones.length) {
      console.warn('[leg-ik] 没有 SkinnedMesh，跳过腿部 IK')
      return null
    }
    const ik = new LegIK(root, opts)
    if (!ik.chains.length) {
      console.warn('[leg-ik] 没有发现腿链（该模型可能没有 Foot0/Hand0）')
      return null
    }
    console.log('[leg-ik] 腿部 IK 已启用（自研 CCD），链数=', ik.chains.length,
      '带游戏接触点=', ik.contactChains,
      ik.chains.map((c) => `${c.joints.map((j) => j.name).join('>')}>${c.effector.name}`
        + `[${c.kind}]`
        + (c.contact ? `@${c.contact.name}(lift=${c.lift.toFixed(3)})` : '@防穿地')).join(' | '))
    return ik
  }

  // ── 链发现（B2b，2026-11-17）─────────────────────────────────────
  // 旧实现硬编码泡狐的 3 节命名（L_LegU0→L_LegL0→L_Foot0、L_ArmU0→L_ArmL0→L_Hand0），
  // 换模型必失效：150/156 是 4 节链（多 LegU1）、156 只有后腿（无 Hand0）、078 后腿 5 节。
  private discover(): LegIKChain[] {
    const skinned = this.root.getObjectByProperty('isSkinnedMesh', true) as THREE.SkinnedMesh
    const bones = skinned.skeleton.bones
    const isLimbBone = (n: string): boolean =>
      /_(Leg|Arm|Hand|Foot|Palm)/i.test(n) &&
      !/_(IK|Const\d|CH_|HJ|fur|twist)/i.test(n)
    /** 末端候选：L_Foot0 / R_Hand0 / L_Palm0（排除趾骨 Foot1/2、接触点 *_IK、*_Const0） */
    const endRe = /^([LR])_(?:[A-Za-z0-9]+_)?(Foot|Hand|Palm)0$/
    const discoverJoints = (effector: THREE.Bone): THREE.Bone[] => {
      const joints: THREE.Bone[] = []
      let cur: THREE.Object3D | null = effector.parent
      while (cur && joints.length < 4) {
        const b = cur as THREE.Bone
        if (!b.isBone || !isLimbBone(b.name)) break
        joints.push(b)
        cur = b.parent
      }
      joints.reverse()
      return joints
    }
    // 绑定姿势的矩阵：rest 高度要在这时量（此时骨骼还是 glTF 的 rest）
    this.root.updateMatrixWorld(true)
    // 身体左右/前后轴（水平化）：P0-2/P0-3 的 pitch/roll/轴的语义基准
    this.bodyRight.set(1, 0, 0)
    this.bodyForward.set(0, 0, 1)
    if (this.hip) {
      this.hip.getWorldQuaternion(_qFoot)
      this.bodyRight.applyQuaternion(_qFoot)
      this.bodyForward.applyQuaternion(_qFoot)
    }
    this.bodyRight.y = 0
    this.bodyRight.normalize()
    this.bodyForward.y = 0
    this.bodyForward.normalize()
    const out: LegIKChain[] = []
    for (const en of bones) {
      const m = endRe.exec(en.name)
      if (!m) continue
      const side = m[1]
      const kind: 'hind' | 'fore' = m[2] === 'Foot' ? 'hind' : 'fore'
      const joints = discoverJoints(en)
      if (!joints.length) {
        console.warn('[leg-ik] 找不到该脚的上游关节，跳过:', en.name)
        continue
      }
      const ikNames = kind === 'hind'
        ? [`${side}_Foot_IK`, `${side}_Leg_IK`]
        : [`${side}_Hand_IK`, `${side}_Arm_IK`]
      let contactObj: THREE.Object3D | null = null
      for (const nm of ikNames) {
        contactObj = this.root.getObjectByName(nm) ?? null
        if (contactObj) break
      }
      const contact = this.useContact ? contactObj : null
      let lift = 0
      if (contact) {
        const ey = en.getWorldPosition(new THREE.Vector3()).y
        const cy = contact.getWorldPosition(new THREE.Vector3()).y
        lift = ey - cy
      }
      const restY = en.getWorldPosition(new THREE.Vector3()).y
      // rest 时「脚底法线」的局部方向：世界 -Y 变到脚掌局部空间。
      // 脚踩地时脚底法线就是世界向下，所以这个局部轴 = 脚底法线。
      const restFootNormal = new THREE.Vector3(0, -1, 0)
      en.getWorldQuaternion(_qFoot)
      // rest 世界四元数：脚旋转限幅/锁旋转轴的基准（先存再 invert）
      const restWorldQ = _qFoot.clone()
      restFootNormal.applyQuaternion(_qFoot.invert()).normalize()
      const target = new THREE.Object3D()
      target.name = 'ik_' + en.name
      this.root.add(target)
      let toe: THREE.Bone | null = null
      for (const ch of en.children) {
        const b = ch as THREE.Bone
        if (b.isBone) {
          toe = b
          break
        }
      }
      out.push({
        joints, kind, effector: en, target, contact, lift, toe,
        rawY: 0, solvedY: 0, appliedDeg: 0, lockX: null, lockZ: null,
        prevRawY: null, smoothY: null,
        grounded: false, grounding: false, groundY: null, restGroundY: restY,
        restFootNormal, restWorldQ,
        footVerts: [], footBottomRestY: null, toeRestY: null, toeTarget: null,
        footBottomY: null, footErr: 0, footCorrect: 0, groundLevel: 0,
        groundNormal: new THREE.Vector3(0, 1, 0),
        footVelY: 0, footVelXZ: 0, prevFootWorld: null,
        toeBottomY: null, heelBottomY: null, leftBottomY: null, rightBottomY: null,
        toePoint: new THREE.Vector3(), heelPoint: new THREE.Vector3(),
        leftPoint: new THREE.Vector3(), rightPoint: new THREE.Vector3(),
        rotPitchDeg: 0, rotRollDeg: 0, rotFix: new THREE.Quaternion(), lockQ: null,
      })
    }
    return out
  }

  // ── P0-1 脚底标定与采样（2026-11-19）───────────────────────────
  /**
   * 标定：
   *   1. 收集每条链「脚部骨骼主导的蒙皮顶点」（Foot0 及所有趾骨）；
   *   2. rest 姿态下采样一次脚底蒙皮最低点（footBottomRestY）；
   *   3. 算 toeTarget = toeRestY - footBottomRestY（诊断/参考；闭环实测用蒙皮采样）。
   *
   * 一次性成本 = 全模型顶点数（082 约 12 万，几十 ms），只在模型加载时执行；
   * 之后每帧只对候选顶点（082 约 1.5k）做蒙皮变换。
   */
  private calibrateFeet(): void {
    // 1) 每条链的脚部骨骼名 → 链下标（effector 及其所有子孙：Foot1/Foot2/…）
    const boneToChains = new Map<string, number[]>()
    for (let ci = 0; ci < this.chains.length; ci++) {
      const seen = new Set<THREE.Object3D>()
      const walk = (o: THREE.Object3D): void => {
        if (seen.has(o)) return
        seen.add(o)
        // 只收脚部命名的骨骼：脚骨子树下的毛发/物理/接触点骨骼不计入脚底
        if (o.name && FOOT_BONE_RE.test(o.name)) {
          const arr = boneToChains.get(o.name)
          if (arr) {
            if (!arr.includes(ci)) arr.push(ci)
          } else boneToChains.set(o.name, [ci])
        }
        for (const ch of o.children) walk(ch)
      }
      walk(this.chains[ci].effector)
    }

    // 2) 遍历所有蒙皮网格，把「主导骨骼属于某条链脚部」的顶点收进该链
    const skinned: THREE.SkinnedMesh[] = []
    const skeletons = new Set<THREE.Skeleton>()
    this.root.traverse((o) => {
      const m = o as THREE.SkinnedMesh
      if (m.isSkinnedMesh && m.geometry?.attributes?.position) {
        skinned.push(m)
        if (m.skeleton) skeletons.add(m.skeleton)
      }
    })
    this.footSkeletons = [...skeletons]
    // getVertexPosition() 用 skeleton.boneMatrices，采样前必须更新一次
    for (const sk of this.footSkeletons) sk.update()

    let total = 0
    for (const mesh of skinned) {
      const geo = mesh.geometry
      const pos = geo.attributes.position
      const si = geo.attributes.skinIndex as THREE.BufferAttribute | undefined
      const sw = geo.attributes.skinWeight as THREE.BufferAttribute | undefined
      if (!si || !sw) continue
      const bones = mesh.skeleton.bones
      for (let v = 0; v < pos.count; v++) {
        // 主导骨骼 = 4 个 skin 影响里权重最大的那个
        let bestW = -1
        let best = -1
        for (let k = 0; k < 4; k++) {
          const w = sw.getComponent(v, k)
          if (w > bestW) {
            bestW = w
            best = si.getComponent(v, k)
          }
        }
        if (best < 0 || best >= bones.length || bestW <= 0) continue
        const chains = boneToChains.get(bones[best].name)
        if (!chains) continue
        for (const ci of chains) this.chains[ci].footVerts.push({ mesh, index: v, sides: 0 })
        total++
      }
    }

    // 3) P0-2 四点分组：rest 姿态下按「脚掌前向 / 身体左右」投影，各取 30% 分位，
    //    前(趾侧)/后(踵侧)/左/右 四组分别打位掩码。脚底有凹凸时用四组最低点
    //    拟合脚底平面，比「rest 单点法线」准（对应游戏 ToeContact*/ToeHeight 的思路）。
    for (const c of this.chains) {
      if (!c.footVerts.length) continue
      const eff = c.effector.getWorldPosition(new THREE.Vector3())
      const toeW = c.toe ? c.toe.getWorldPosition(new THREE.Vector3()) : null
      const fwd = toeW ? new THREE.Vector3().subVectors(toeW, eff) : new THREE.Vector3()
      fwd.y = 0
      if (fwd.lengthSq() < 1e-8) fwd.copy(this.bodyForward)
      fwd.normalize()
      const right = this.bodyRight
      const fVals: number[] = []
      const rVals: number[] = []
      const yVals: number[] = []
      const tmp = new THREE.Vector3()
      for (const rec of c.footVerts) {
        rec.mesh.getVertexPosition(rec.index, tmp)
        tmp.applyMatrix4(rec.mesh.matrixWorld)
        fVals.push(tmp.dot(fwd))
        rVals.push(tmp.dot(right))
        yVals.push(tmp.y)
      }
      // 只把「脚底附近」的顶点纳入分组：脚底最低点 +12cm 以内。
      // 否则后组会混进脚背/小腿（082 实测会被判成「后踵悬空」50cm）。
      let minY = Infinity
      for (const y of yVals) if (y < minY) minY = y
      const band = minY + 0.12
      const selF: number[] = []
      const selR: number[] = []
      for (let i = 0; i < yVals.length; i++) {
        if (yVals[i] <= band) {
          selF.push(fVals[i])
          selR.push(rVals[i])
        }
      }
      const pct = (arr: number[], p: number): number => {
        if (!arr.length) return 0
        const s = arr.slice().sort((a, b) => a - b)
        return s[Math.min(s.length - 1, Math.max(0, Math.floor(s.length * p)))]
      }
      const fHi = pct(selF, 0.7)
      const fLo = pct(selF, 0.3)
      const rHi = pct(selR, 0.7)
      const rLo = pct(selR, 0.3)
      for (let i = 0; i < c.footVerts.length; i++) {
        let sides = 0
        if (yVals[i] <= band) {
          if (fVals[i] >= fHi) sides |= 1 // 前（趾侧）
          if (fVals[i] <= fLo) sides |= 2 // 后（踵侧）
          if (rVals[i] >= rHi) sides |= 4 // 左
          if (rVals[i] <= rLo) sides |= 8 // 右
        }
        c.footVerts[i].sides = sides
      }
      // 2026-11-25 诊断：sides 全为 0 会导致 toeBottomY/heelBottomY 永远 null（两点接触无效果）
      if (c.footVerts.length > 0) {
        let nToe = 0
        let nHeel = 0
        let nLeft = 0
        let nRight = 0
        for (const v of c.footVerts) {
          if (v.sides & 1) nToe++
          if (v.sides & 2) nHeel++
          if (v.sides & 4) nLeft++
          if (v.sides & 8) nRight++
        }
        console.log('[leg-ik] 脚底分组', c.effector.name,
          '顶点', c.footVerts.length,
          '趾', nToe, '踵', nHeel, '左', nLeft, '右', nRight,
          'band', isFinite(band) ? band.toFixed(3) : 'Inf')
      }
    }

    // 4) rest 标定（此刻骨骼仍是 glTF 的绑定姿势）
    this.sampleFootBottom()
    for (const c of this.chains) {
      c.footBottomRestY = c.footBottomY
      c.toeRestY = c.toe ? c.toe.getWorldPosition(new THREE.Vector3()).y : null
      c.toeTarget = c.toeRestY !== null && c.footBottomRestY !== null
        ? c.toeRestY - c.footBottomRestY
        : null
      // rest 采样只作标定；闭环从动画第一帧重新采样，避免把 rest 高度当成当前误差
      c.footBottomY = null
      c.footErr = 0
      c.toeBottomY = null
      c.heelBottomY = null
      c.leftBottomY = null
      c.rightBottomY = null
    }
    const withVerts = this.chains.filter((c) => c.footVerts.length > 0).length
    if (total > 0) {
      console.log('[leg-ik] 脚底标定：候选顶点', total,
        `（${withVerts}/${this.chains.length} 条链）`)
    } else {
      console.warn('[leg-ik] 未找到脚底候选顶点，脚底闭环无反馈（只保留原脚踝逻辑）')
    }
  }

  /**
   * 采样每条链的「脚底蒙皮最低世界 Y」，以及 P0-2 的前/后/左/右四组最低点。
   * 必须在对齐脚底（alignFoot）之后调用，值才反映最终姿态。
   */
  private sampleFootBottom(): void {
    if (!this.footSkeletons.length) return
    for (const sk of this.footSkeletons) sk.update()
    for (const c of this.chains) {
      if (!c.footVerts.length) continue
      let min = Infinity
      let minToe = Infinity
      let minHeel = Infinity
      let minLeft = Infinity
      let minRight = Infinity
      for (const rec of c.footVerts) {
        rec.mesh.getVertexPosition(rec.index, _vFoot)
        _vFoot.applyMatrix4(rec.mesh.matrixWorld)
        if (_vFoot.y < min) min = _vFoot.y
        const sides = rec.sides
        if (sides !== 0) {
          if ((sides & 1) !== 0 && _vFoot.y < minToe) {
            minToe = _vFoot.y
            c.toePoint.copy(_vFoot)
          }
          if ((sides & 2) !== 0 && _vFoot.y < minHeel) {
            minHeel = _vFoot.y
            c.heelPoint.copy(_vFoot)
          }
          if ((sides & 4) !== 0 && _vFoot.y < minLeft) {
            minLeft = _vFoot.y
            c.leftPoint.copy(_vFoot)
          }
          if ((sides & 8) !== 0 && _vFoot.y < minRight) {
            minRight = _vFoot.y
            c.rightPoint.copy(_vFoot)
          }
        }
      }
      if (min !== Infinity) {
        c.footBottomY = min
        c.footErr = min - this.footTargetY
      }
      c.toeBottomY = minToe === Infinity ? null : minToe
      c.heelBottomY = minHeel === Infinity ? null : minHeel
      c.leftBottomY = minLeft === Infinity ? null : minLeft
      c.rightBottomY = minRight === Infinity ? null : minRight
    }
  }

  /**
   * P0-2 脚旋转限幅 + P0-3 锁旋转轴（对应游戏 FootPitchLimit / FootRollLimit /
   * FootLockRotOption）。都在解算之后做、只改脚踝（effector）自身旋转，不动链上关节，
   * 所以不会把 IK 解算结果重新拉坏；脚底位置由 P0-1 闭环负责。
   *
   * 轴语义（实测 082/150/156）：
   *   - 绕竖直世界 Y 的旋转 = yaw（脚尖随身体转）→ 保留；
   *   - 剩余 swing 按身体左右轴（bodyRight）/ 前后轴（bodyForward）分解成 pitch / roll。
   */
  private applyRotLimitAndLock(c: LegIKChain, dt: number): void {
    const parent = c.effector.parent
    if (!parent) return
    // 本帧动画 + CCD 解算后的世界朝向；上一帧的修正已被 mixer 写回动画值覆盖
    c.effector.getWorldQuaternion(_qAnim)
    _qNow.copy(_qAnim)
    let applied = false

    // ── P0-2 脚掌水平限幅（只在钉地且着地时生效；渐进夹回，不硬夹）──
    // 2026-11-19 晚：用户反馈「脚底最低点已贴地，但脚掌仍翘起」——
    // 原来限幅的是「相对 rest 的 swing」，而 082/150 的 rest 脚掌本身就前倾很多，
    // 相对 rest 偏 20° 时绝对倾角已经 25~34°（脚掌立起来、后踵抬起）。
    // 改为限幅「脚底法线相对世界 -Y 的绝对倾角」：脚底最低点贴地（P0-1）+
    // 脚掌趋于水平（P0-2），两个反馈各自收敛，互不打架。
    if (this.rotLimitEnabled && this.groundLock && c.grounded) {
      // 叠加跨帧累积的修正后，量脚底法线的世界倾角。
      // 法线来源用 rest 时记录的「脚底法线」（世界 -Y 在脚踝局部的方向）——
      // 2026-11-19 晚试过「四点最低点拟合平面」，但脚爪凹凸时四组最低点常挤在趾尖，
      // 拟合出的法线噪声大（082 倾角回到 28°、156 悬空 8cm），已回退。
      // 四点采样（toeBottomY/heelBottomY…）保留为诊断：看趾/踵是否都落地。
      _qNow.copy(_qAnim).premultiply(c.rotFix)
      _vNormal.copy(c.restFootNormal).applyQuaternion(_qNow).normalize()
      // 2.4：目标 = 地面法线取反（斜坡上脚掌贴合坡面）；平地时即世界 -Y，与旧行为一致
      _vTargetDown.copy(c.groundNormal).negate().normalize()
      const cosT = Math.max(-1, Math.min(1, _vNormal.dot(_vTargetDown)))
      const theta = Math.acos(cosT) // 脚底法线与目标方向的夹角（弧度）
      let pitch = 0
      let roll = 0
      if (theta > 1e-4) {
        // 把脚底法线转向目标方向的旋转轴（在水平面内），再分解到身体左右/前后轴
        _vAxis.crossVectors(_vNormal, _vTargetDown)
        if (_vAxis.lengthSq() > 1e-10) {
          _vAxis.normalize()
          const deg = (theta * 180) / Math.PI
          pitch = deg * _vAxis.dot(this.bodyRight)
          roll = deg * _vAxis.dot(this.bodyForward)
        }
      }
      c.rotPitchDeg = pitch
      c.rotRollDeg = roll
      // 逐脚限幅：前/后腿可各自覆盖（游戏 Fore*/Back* 参数分组的对应）
      const isFore = c.kind === 'fore'
      const pitchLimit = isFore
        ? (this.foreFootPitchLimit ?? this.footPitchLimit)
        : (this.hindFootPitchLimit ?? this.footPitchLimit)
      const rollLimit = isFore
        ? (this.foreFootRollLimit ?? this.footRollLimit)
        : (this.hindFootRollLimit ?? this.footRollLimit)
      const overP = pitch - Math.max(-pitchLimit, Math.min(pitchLimit, pitch))
      const overR = roll - Math.max(-rollLimit, Math.min(rollLimit, roll))
      const k = Math.min(1, dt * this.rotLimitRate)
      if (overP !== 0 || overR !== 0) {
        // 把「超限部分」按速率累积进 rotFix（把脚底法线往 -Y 转）；下一帧动画重置后重新叠加
        _qFix.setFromAxisAngle(this.bodyRight, (overP * k * Math.PI) / 180)
        _qAxisRot.setFromAxisAngle(this.bodyForward, (overR * k * Math.PI) / 180)
        _qFix.multiply(_qAxisRot)
        c.rotFix.premultiply(_qFix)
        _qNow.copy(_qAnim).premultiply(c.rotFix)
        applied = true
      } else if (Math.abs(c.rotFix.w) < 0.9999999) {
        // 动画姿态回落到限幅内：累积修正平滑衰减回 identity，避免永久偏移
        c.rotFix.slerp(_qIdentity, k)
        if (Math.abs(c.rotFix.w) > 0.9999999) c.rotFix.identity()
        _qNow.copy(_qAnim).premultiply(c.rotFix)
        applied = true
      }
    } else {
      c.rotPitchDeg = 0
      c.rotRollDeg = 0
      c.rotFix.identity()
    }

    // ── P0-3 锁旋转轴（对应 FootLockRotOption；锁脚生效时按需锁某世界轴）──
    if (this.footLock && this.lockRotOption !== 'none' && this.groundLock) {
      const locked = c.grounded && (c.kind === 'hind' || this.lockAllFeet)
      if (!locked) {
        c.lockQ = null
      } else {
        if (!c.lockQ) c.lockQ = _qNow.clone()
        _qDelta.copy(_qNow).multiply(_qRestInv.copy(c.lockQ).invert())
        if (_qDelta.w < 0) {
          _qDelta.set(-_qDelta.x, -_qDelta.y, -_qDelta.z, -_qDelta.w)
        }
        const axis = this.lockRotOption === 'x'
          ? this.bodyRight
          : this.lockRotOption === 'y'
            ? _vUp
            : this.bodyForward
        // twist 绕 axis：四元数向量部分在 axis 上的投影
        const d = _qDelta.x * axis.x + _qDelta.y * axis.y + _qDelta.z * axis.z
        _qTwist.set(d * axis.x, d * axis.y, d * axis.z, _qDelta.w)
        if (_qTwist.lengthSq() > 1e-12) {
          _qTwist.normalize()
          // 去掉绕该轴的 twist，只保留其余旋转，乘回锁定基准 → 该轴被「硬锁」
          // （动画每帧会重置脚踝旋转，硬锁等价于把动画该轴分量完全滤掉，视觉上仍是连续的）
          _qTarget.copy(_qDelta).multiply(_qTwistInv.copy(_qTwist).invert()).multiply(c.lockQ)
          _qNow.copy(_qTarget)
          applied = true
        }
      }
    } else {
      c.lockQ = null
    }

    if (applied) {
      parent.getWorldQuaternion(_qParent)
      c.effector.quaternion.copy(_qParent.invert().multiply(_qNow))
      c.effector.updateMatrixWorld(true)
    }
  }

  // ── 状态 ──────────────────────────────────────────────────────────
  /** 换动作时调用：清空脚锁基准与「贴地高度」学习值 */
  resetForClip(): void {
    for (const c of this.chains) {
      c.lockX = null
      c.lockZ = null
      c.groundY = null
      // P0-1/P0-3：脚底闭环累积量与锁旋转基准也必须清，否则新动作第一帧会突然一沉
      c.footCorrect = 0
      c.footBottomY = null
      c.lockQ = null
      c.rotPitchDeg = 0
      c.rotRollDeg = 0
      c.rotFix.identity()
      // 2026-11-24：漏了 smoothY —— 它是「上一帧的渐进平滑值」，换动作/循环时不清
      // 会让脚从旧值花几帧追到新目标，表现为循环接缝处的轻微抽动。
      c.smoothY = null
      // 2026-11-24：prevFootWorld / prevRawY 也没清 —— 切动作后第一帧会用
      // 「上一个动作的脚位置」算 footVelXZ / footVelY，得到虚假的巨大速度，
      // 影响 grounded / footStill / autoFootLock 判定。
      // 表现为：切到静态动作（如 06_032_Loop，无动画）时被残留状态拽得动作扭曲。
      c.prevFootWorld = null
      c.prevRawY = null
      c.toeTarget = null
      // 速度也要归零：update() 里只有 prevFootWorld 存在时才重算 footVelXZ/Y，
      // 清 null 后第一帧不会重算，会保留上个动作的巨大速度值。
      c.footVelXZ = 0
      c.footVelY = 0
    }
  }

  setGroundLock(on: boolean): boolean {
    this.groundLock = !!on
    if (!this.groundLock) this.clearFootLocks()
    return this.groundLock
  }

  /**
   * 循环接缝处调用（2026-11-24）：只清 smoothY，**不清** groundY。
   *
   * 背景：动画数据首末帧已验证一致（glb 里最大差 0.00083），但 smoothY 是
   * 「上一帧的渐进平滑值」。AnimationMixer 循环播放时不会触发 resetForClip，
   * 于是末帧的 smoothY 带回首帧，脚要花几帧才追到目标 → **循环接缝的轻微抽动**。
   *
   * 只清 smoothY 而不清 groundY：保留贴地高度学习值，避免每圈重新学导致首帧不准。
   */
  resetSmooth(): void {
    for (const c of this.chains) c.smoothY = null
  }

  setFootLock(on: boolean): boolean {
    this.footLock = !!on
    this.clearFootLocks()
    return this.footLock
  }

  setEnabled(on: boolean): boolean {
    this.enabled = !!on
    return this.enabled
  }

  /** 开关 groundY 学习（切动作的 fadeIn 期间关掉，避免学到 rest 姿态的高度） */
  setLearning(on: boolean): boolean {
    this.learning = !!on
    return this.learning
  }

  /** 调 IK 目标高度偏移（米）：负=把脚压向地面，正=抬起 */
  setGroundOffset(v: number): number {
    this.groundOffset = Math.max(-0.5, Math.min(0.5, Number(v) || 0))
    this.clearFootLocks()
    return this.groundOffset
  }

  /** 脚掌贴地开关（只在钉地模式下生效；关掉则脚掌跟随动画/CCD 自由旋转） */
  setAlignFoot(on: boolean): boolean {
    this.alignFoot = !!on
    return this.alignFoot
  }

  /** 锁脚是否包含前腿（默认只锁后腿） */
  setLockAllFeet(on: boolean): boolean {
    this.lockAllFeet = !!on
    this.clearFootLocks()
    return this.lockAllFeet
  }

  // ── P0-1/P0-2/P0-3 参数设置（2026-11-19）───────────────────────
  /** 脚底贴地闭环开关（钉地时生效） */
  setFootFix(on: boolean): boolean {
    this.footFix = !!on
    if (!this.footFix) {
      for (const c of this.chains) {
        c.footCorrect = 0
        c.footBottomY = null
      }
    }
    return this.footFix
  }

  /** 脚底闭环增益/速率/单帧上限（米/秒） */
  setFootFixParams(p: { gain?: number; rate?: number; maxStep?: number }): void {
    if (Number.isFinite(p.gain)) this.footGain = Math.max(0, Math.min(1, p.gain as number))
    if (Number.isFinite(p.rate)) this.footRate = Math.max(0.1, Math.min(30, p.rate as number))
    if (Number.isFinite(p.maxStep)) this.footMaxStep = Math.max(0.001, Math.min(0.1, p.maxStep as number))
  }

  /** 脚旋转限幅开关与角度（度） */
  setRotLimit(on: boolean, pitchDeg?: number, rollDeg?: number): boolean {
    this.rotLimitEnabled = !!on
    if (Number.isFinite(pitchDeg)) this.footPitchLimit = Math.max(0, Math.min(90, pitchDeg as number))
    if (Number.isFinite(rollDeg)) this.footRollLimit = Math.max(0, Math.min(90, rollDeg as number))
    return this.rotLimitEnabled
  }

  /** 锁脚时额外锁的旋转轴（none/x/y/z） */
  setLockRotOption(o: string): string {
    const v = String(o).toLowerCase()
    this.lockRotOption = v === 'x' || v === 'y' || v === 'z' ? v : 'none'
    this.clearFootLocks()
    return this.lockRotOption
  }

  /** Cog 开关（A4）：只调 Hip，不参与 IK 循环；默认关闭，需目视确认不振荡后再开 */
  setCog(on: boolean): boolean {
    this.cogEnabled = !!on
    if (!this.cogEnabled) this.clearCogOffset()
    return this.cogEnabled
  }

  private clearCogOffset(): void {
    // mixer 已写入新姿态时，旧偏移已随上一帧一起被覆盖。
    if (this.hip && this.cogEndY !== null && Math.abs(this.hip.position.y - this.cogEndY) <= 1e-9) {
      this.hip.position.y -= this.cogOffset
    }
    this.cogOffset = 0
    this.cogEndY = null
  }

  clearFootLocks(): void {
    for (const c of this.chains) {
      c.lockX = null
      c.lockZ = null
      c.lockQ = null
    }
  }

  /**
   * Cog（吸髋）：把 Hip 上下平移，让四脚整体的「浮空/穿地」量收敛。
   *
   * 关键（避免 e07b048 的振荡）：只改 Hip 位置，不改任何脚的目标；
   * diff 用**上一帧**的 rawY（本帧 IK 还没跑），切断「Cog → 脚位置 → Cog」的反馈环。
   * 先减掉上一帧加过的偏移，再按动画重写后的 Hip 加新偏移，避免无 pos 轨道时累积。
   */
  private applyCog(dt: number): void {
    if (!this.hip) return
    let sum = 0
    let n = 0
    for (const c of this.chains) {
      if (c.groundY === null) continue
      sum += c.rawY - c.groundY
      n++
    }
    if (!n) return
    const diff = sum / n
    // 脚整体高于贴地（diff>0）→ 身体下移；低于（穿地）→ 上移
    const target = Math.max(-this.cogLimit, Math.min(this.cogLimit, -diff * 0.5))
    const next = this.cogOffset + (target - this.cogOffset) * Math.min(1, dt * this.cogRate)
    // 区分两种情况（否则 Cog 会被动画覆盖、完全无效）：
    //   1) 动画每帧重写了 Hip.position（有 pos 轨道）：上一帧的偏移已被覆盖 → 只需加完整 next；
    //   2) 动画没有 Hip pos 轨道：Hip 上还残留上一帧的偏移 → 先减掉旧偏移再加 next。
    // 判据：本帧开始时的 Hip.position.y 是否还等于上一帧结束时的值。
    this.clearCogOffset()
    this.hip.position.y += next
    this.cogEndY = this.hip.position.y
    this.cogOffset = next
  }

  /** 每帧更新（必须在 mixer.update() 之后调用） */
  update(dt: number): void {
    const solving = this.enabled && !this.clipIkOff
    if (!solving) {
      this.clearCogOffset()
      this.clearFootLocks()
    } else if (this.cogEnabled) {
      this.applyCog(dt)
    }
    const tmp = new THREE.Vector3()
    const tmp2 = new THREE.Vector3()
    for (const c of this.chains) {
      c.effector.getWorldPosition(tmp)
      // 记下 IK 之前（纯动画姿势）的脚高：这是「动画原本把脚放多高」的对照值
      c.rawY = tmp.y
      // ── Auto 脚锁（2.3）：脚踝世界速度（对「IK 前」位置求差分；支撑脚≈0）──
      if (c.prevFootWorld) {
        const dts = Math.max(dt, 1e-4)
        c.footVelXZ = Math.hypot(tmp.x - c.prevFootWorld.x, tmp.z - c.prevFootWorld.z) / dts
        c.footVelY = (tmp.y - c.prevFootWorld.y) / dts
      }
      c.prevFootWorld = tmp.clone()
      if (!solving) {
        // 2026-11-24：当前动作在 ikOffClips 里 → 完全跳过 IK，保持动画原样
        // （那些动作的脚本来就该陷地/交叉，拉回地面会变怪）。
        c.solvedY = tmp.y
        c.appliedDeg = 0
        continue
      }
      const isHind = c.kind === 'hind'
      // ── A5 射线地形（2026-11-19）────────────────────────────────
      // 按脚所在世界 XZ 采样地面高度：工坊传入「向地面/地形 mesh 打射线」的回调，
      // 无地形时回退 footTargetY（默认 0）。这样脚能贴斜坡/台阶，而不是死贴 y=0。
      const groundHere = this.groundHeightAt
        ? this.groundHeightAt(tmp.x, tmp.z)
        : this.footTargetY
      c.groundLevel = groundHere
      // 2.4：地面法线（斜坡上脚掌贴合坡面）；无回调 = +Y 平地（P0-2 原行为）
      if (this.groundNormalAt) {
        const gn = this.groundNormalAt(tmp.x, tmp.z)
        if (gn) c.groundNormal.copy(gn).normalize()
        else c.groundNormal.set(0, 1, 0)
      } else {
        c.groundNormal.set(0, 1, 0)
      }
      // ── 贴地高度自适应（B2，2026-11-17）──
      // 本动作播放期间该脚踝出现过的最低世界 Y = 脚踩地时的脚踝高度。
      // 换动作时 resetForClip() 把 groundY 置 null，这里用当帧 rawY 立即兜底，
      // 之后只降不升（避免某一帧抬脚把学习值抬高）。
      if (this.learning && (c.groundY === null || c.rawY < c.groundY)) c.groundY = c.rawY
      const groundY = c.groundY ?? c.rawY
      c.grounded = this.autoFootLock
        // Auto 脚锁（2.3）：支撑脚 = 垂直速度小（≈0）+ 接近贴地高度；
        // 抬脚帧 vy 明显大于 0，据此解除锁脚。只在有根运动的播放里开启。
        ? (Math.abs(c.footVelY) < 0.15 && c.rawY <= groundY + this.landTol)
        : Math.abs(c.rawY - groundY) < this.landTol
      // ── 逐帧「脚是否真的静止」（2026-11-24）──────────────────────
      // 游戏 FootLockMode.Auto 是按「脚落地时」判断的（逐帧），不是整动作判断。
      // 我们原来用「_Loop + 脚踝摆动<45°」判整个动作是否 standing，结果
      // 01_015_Loop / 03_049_Loop（该陷地）/ 04_121_Loop（肢体交叉）也被判成站立，
      // 后腿浮空时被硬拉到 groundY → 动作怪异。
      // 这里改成逐帧：只有脚踝水平速度小（脚真的没在动）才允许「钉地/贴地」。
      // 另加**滞后**：已贴地时用 1.6 倍阈值才解除，避免速度在阈值附近抖动 → 抽动。
      const wasGrounding = c.footCorrect !== 0
      const stillTol = wasGrounding ? this.footLockVelTol * 1.6 : this.footLockVelTol
      const footStill = !Number.isFinite(c.footVelXZ) || c.footVelXZ < stillTol
      // 目标高度：
      //  - 钉地只在后腿「动画里明显浮空」**且脚在动**时拉下来；
      //  - 有游戏接触点：跟随接触点；
      //  - 否则只防穿地：脚踝不低于本链贴地高度 + 3cm。
      // ⚠ 2026-11-24：hindFloating 必须带**滞后** —— 否则 rawY 在阈值附近波动时
      // 判定反复切换，targetY 在 groundY 与「只防穿地」之间跳变（实测 6.5cm，后腿抽动）。
      const hfTol = c.grounding ? 0.16 : 0.12
      const hindFloating = isHind && c.rawY > groundY + hfTol
      c.grounding = hindFloating && footStill
      let targetY: number
      if (this.groundLock && hindFloating && footStill) targetY = groundY
      else if (c.contact) targetY = c.contact.getWorldPosition(tmp2).y + c.lift
      else targetY = Math.max(c.rawY, groundY + 0.03)
      // 偏移只在「钉地」时生效：行走/扑击时压脚会穿地
      if (this.groundLock) targetY += this.groundOffset
      // ── P0-1 脚底贴地闭环（2026-11-19）────────────────────────────
      // 反馈对象是「脚底蒙皮最低点」（上一帧解算后采样），不是脚踝：
      //   footBottomY > 0（悬空）→ 脚踝目标往下压；< 0（穿地）→ 往上抬。
      // 只改 targetY、不动脚掌朝向 —— 这是避开「转脚/穿地」两次失败的关键。
      // 低增益 + 单帧上限 + 速率渐进（e07b048 振荡教训），只在钉地且着地时累积。
      if (this.groundLock) {
        // 脚底误差相对「脚所在位置的地面高度」（A5 地形），不是固定 0
        c.footErr = c.footBottomY === null ? 0 : c.footBottomY - groundHere
        if (this.footFix && c.grounded && footStill && c.footBottomY !== null) {
          const err = c.footBottomY - groundHere
          const step = -err * this.footGain * Math.min(1, dt * this.footRate)
          c.footCorrect += Math.max(-this.footMaxStep, Math.min(this.footMaxStep, step))
          c.footCorrect = Math.max(-this.footLimit, Math.min(this.footLimit, c.footCorrect))
          targetY += c.footCorrect
        }
      } else {
        // 行走/非钉地：闭环修正必须归零，否则切回待机时脚会突然一沉
        c.footCorrect = 0
      }
      // 渐进修正：不瞬移，向目标收敛
      c.smoothY = c.smoothY === null
        ? targetY
        : c.smoothY + (targetY - c.smoothY) * Math.min(1, dt * this.applyRate)
      // 脚锁原位（只锁后腿；前腿链短，锁 X/Z 会拧肩/肘）
      // 2026-11-24：额外要求「脚踝水平速度小」——否则行走动画的脚会被钉在原地。
      // 2026-11-24 追加**滞后**：已锁时用 1.6 倍阈值才解锁，避免脚踝速度在阈值附近
      // 抖动导致「锁→解→锁」反复 → 表现为静止动画的抽动。
      // 脚锁原位（只锁后腿；前腿链短，锁 X/Z 会拧肩/肘）
      // ⚠ 2026-11-24：**移除了 footStill 判断**。
      // 原因：像 em0082_09_008_Loop 这种「本应固定四足」的动作，动画里脚踝本身在漂移
      // （30fps 采样下 4.6cm/帧 ≈ 2.76 m/s），footStill（<0.5 m/s）永远不满足 →
      // 锁脚形同虚设，脚跟着漂移，看起来就是「抽动」。
      // 行走类动作（脚周期摆动）靠 motion.ts 的 standing 判断 + ikOffClips 处理，
      // 不在这里用速度区分 —— 因为「漂移」和「摆动」速度都很大，速度区分不了。
      if (this.footLock && c.grounded && (isHind || this.lockAllFeet)) {
        if (c.lockX === null || c.lockZ === null) {
          c.lockX = tmp.x
          c.lockZ = tmp.z
        }
        tmp.x = c.lockX
        tmp.z = c.lockZ
      } else {
        // ⚠ 2026-11-24：原来这里是 `else if (!this.footLock)` —— 只在「关掉锁脚」时清除。
        // 于是 footLock=true 但**当帧不满足条件**（脚在动/未着地）时 lockX 保持旧值，
        // 下一帧重新满足条件就被拉回**旧位置**而不是当前位置 → 跳变/抽动
        // （用户实测：同时开「四足锁脚」+「脚锁原位」时 09_008_Loop 抖动）。
        // 现在任何不满足条件的情况都清除，下次锁定重新记录当前位置。
        c.lockX = null
        c.lockZ = null
      }
      tmp.y = c.smoothY ?? targetY
      c.target.position.copy(this.root.worldToLocal(tmp.clone()))
      c.appliedDeg = this.solve(c)
      // 防穿地兜底：脚趾低于地面时，再抬高脚踝补一次
      if (c.toe) {
        const toeY = c.toe.getWorldPosition(tmp2).y
        if (toeY < 0.02) {
          tmp.y = (c.smoothY ?? targetY) + (0.02 - toeY)
          c.target.position.copy(this.root.worldToLocal(tmp.clone()))
          c.appliedDeg += this.solve(c)
        }
      }
      c.effector.getWorldPosition(tmp)
      c.solvedY = tmp.y
      // 脚掌贴地：把脚掌世界朝向固定回「Hip 当前旋转 × rest 时脚掌相对 Hip 的旋转」。
      // CCD 只把脚踝拉到目标点，不管脚掌朝向 —— 脚踝下移时脚掌会跟着链的角度翘起来，
      // 看起来「脚掌不水平」。这里在解算后把脚掌旋转纠正回去（只在钉地模式下做，
      // 行走/扑击时不干预动画的脚掌动作）。
      if (this.groundLock && this.alignFoot) {
        const parent = c.effector.parent
        if (parent) {
          // 脚掌贴地：把「脚底法线」（rest 时记录的局部轴）对齐到世界 -Y。
          // 之前对齐的是「相对 Hip 的 rest 旋转」——身体倾斜时脚掌跟着倾斜，看起来还在转；
          // 对齐世界 -Y 才是真正的「与地面平行」。
          c.effector.getWorldQuaternion(_qFoot)
          _vNormal.copy(c.restFootNormal).applyQuaternion(_qFoot).normalize()
          const dot = Math.max(-1, Math.min(1, _vNormal.dot(_vDown)))
          const ang = Math.acos(dot)
          if (ang > 1e-3) {
            _vAxis.crossVectors(_vNormal, _vDown)
            if (_vAxis.lengthSq() > 1e-12) {
              _vAxis.normalize()
              _qR.setFromAxisAngle(_vAxis, ang)
              _qWant.copy(_qR).multiply(_qFoot)
              parent.getWorldQuaternion(_qParent)
              c.effector.quaternion.copy(_qParent.invert().multiply(_qWant))
              c.effector.updateMatrixWorld(true)
              c.effector.getWorldPosition(tmp)
              c.solvedY = tmp.y
            }
          }
        }
      }
      // P0-2 旋转限幅 → P0-3 锁旋转轴（都在平移闭环与脚掌贴地之后，方案顺序）
      this.applyRotLimitAndLock(c, dt)
      // 脚趾两点接触（2026-11-25）：**必须放在旋转限幅之后**——
      // 之前放在限幅之前，applyRotLimitAndLock 会把脚掌又「限幅」回水平，
      // 两点接触的旋转被立刻抵消 → 实机表现为「无效果」（诊断：数据有值、pitch 约 10°）。
      if (this.toeContact) this.applyToeContact(c, dt)
    }
    // P0-1：解算完再采样脚底蒙皮最低点（供下一帧闭环/两点接触使用）。
    // ⚠ 2026-11-25：条件不能再要求 groundLock —— 两点接触是独立开关，
    // 而 groundLock 只在「_Loop 且脚踝摆动小」的动作上为 true。之前把它绑在
    // groundLock 上，导致大多数动作里 toeBottomY/heelBottomY 永远是 null → 无效果。
    // sampleFootBottom 每帧上千顶点，只在真的有人要用时才跑。
    if (solving && (this.footFix || this.toeContact || this.groundLock)) this.sampleFootBottom()
  }

  /**
   * 脚趾两点接触（2026-11-25，默认关闭）。
   *
   * 用「趾侧最低点」（toeBottomY）与「踵侧最低点」（heelBottomY）的高度差，
   * 给脚掌一个俯仰修正，让两点都接近地面。
   *
   * 与「四点拟合平面」的区别：只取两点、不做平面拟合 —— 2026-11-19 试过四点拟合，
   * 脚爪凹凸时四组最低点常挤在趾尖，法线噪声大（082 倾角回到 28°、156 悬空 8cm），已回退。
   */
  private applyToeContact(c: LegIKChain, dt: number): void {
    const toeY = c.toeBottomY
    const heelY = c.heelBottomY
    if (toeY === null || heelY === null) return
    // 用「趾侧最低点 → 踵侧最低点」的世界向量，把它的 Y 分量转到 0（两点等高 = 两点都贴地）。
    //
    // ⚠ 2026-11-25 第一次实现是按 pitch 角绕 bodyRight 旋转，实机反馈「勾选后趾尖翘得更多」
    // （方向反了）。原因：bodyRight 是「身体」右轴，而脚掌的前后轴在模型朝向/脚爪形状
    // 不同的情况下不一定与身体轴一致。改用几何法直接对齐两点连线，不依赖任何身体轴。
    _vAxis.subVectors(c.toePoint, c.heelPoint) // 趾 - 踵
    if (_vAxis.lengthSq() < 1e-6) return
    _vNormal.set(_vAxis.x, 0, _vAxis.z) // 水平化
    if (_vNormal.lengthSq() < 1e-6) return
    _vAxis.normalize()
    _vNormal.normalize()
    const ang = _vAxis.angleTo(_vNormal)
    if (ang < 1e-3) return // 已经水平，不用修
    // 软限幅 ±20°：脚爪凹凸时两点连线可能有噪声，避免脚掌被拧过头。
    // 2026-11-26 试过 40° + rate 60（激进参数），结果过冲更差（gap 反而增大 159%），
    // 离线对比证明 20°/20 是较优点，已回退。
    const lim = (20 * Math.PI) / 180
    const use = Math.min(ang, lim)
    _qR.setFromUnitVectors(_vAxis, _vNormal)
    if (use < ang) _qR.slerp(_qIdentity, 1 - use / ang)
    // 渐进：每帧只应用 dt×rate 比例（见 toeContactRate 注释，否则会正反馈振荡）
    const k = Math.min(1, Math.max(0, dt * this.toeContactRate))
    if (k < 1) _qR.slerp(_qIdentity, 1 - k)
    if (k <= 1e-6) return
    const parent = c.effector.parent
    if (!parent) return
    c.effector.getWorldQuaternion(_qFoot)
    _qWant.copy(_qR).multiply(_qFoot)
    parent.getWorldQuaternion(_qParent)
    c.effector.quaternion.copy(_qParent.invert().multiply(_qWant))
    c.effector.updateMatrixWorld(true)
  }

  /**
   * 通用 CCD：把 effector 拉向 target，只改链上关节的局部旋转。
   * 链长不固定（2~4 节），按「末端 → 根」逐个转，等价于标准 CCD。
   * 返回累计施加角度（度）。
   */
  private solve(c: LegIKChain): number {
    const linkPos = new THREE.Vector3()
    const effPos = new THREE.Vector3()
    const targetPos = new THREE.Vector3()
    const invQ = new THREE.Quaternion()
    const scale = new THREE.Vector3()
    const effDir = new THREE.Vector3()
    const tarDir = new THREE.Vector3()
    const axis = new THREE.Vector3()
    const dq = new THREE.Quaternion()

    c.target.updateWorldMatrix(true, false)
    targetPos.setFromMatrixPosition(c.target.matrixWorld)
    c.effector.getWorldPosition(effPos)
    if (effPos.distanceTo(targetPos) < 1e-4) return 0

    let applied = 0
    const links = c.joints.slice().reverse()
    for (let it = 0; it < this.iterations; it++) {
      let moved = false
      for (const link of links) {
        link.matrixWorld.decompose(linkPos, invQ, scale)
        invQ.invert()
        c.effector.getWorldPosition(effPos)
        effDir.subVectors(effPos, linkPos).applyQuaternion(invQ).normalize()
        tarDir.subVectors(targetPos, linkPos).applyQuaternion(invQ).normalize()
        let angle = Math.acos(Math.min(1, Math.max(-1, effDir.dot(tarDir))))
        if (angle < 1e-4) continue
        if (angle > this.maxStep) angle = this.maxStep
        axis.crossVectors(effDir, tarDir)
        if (axis.lengthSq() < 1e-10) continue
        axis.normalize()
        dq.setFromAxisAngle(axis, angle)
        link.quaternion.multiply(dq)
        link.updateMatrixWorld(true)
        applied += angle
        moved = true
      }
      if (!moved) break
      c.effector.getWorldPosition(effPos)
      if (effPos.distanceTo(targetPos) < 5e-3) break
    }
    return (applied * 180) / Math.PI
  }

  /** 诊断用：当前各链状态 */
  report(): LegIKReport {
    return {
      enabled: true,
      on: this.enabled,
      contactChains: this.contactChains,
      cog: { on: this.cogEnabled, offset: +this.cogOffset.toFixed(4) },
      chains: this.chains.map((c) => {
        const ty = c.contact
          ? c.contact.getWorldPosition(new THREE.Vector3()).y + c.lift
          : Math.max(c.rawY, 0)
        return {
          foot: c.effector.name,
          kind: c.kind,
          contact: c.contact ? c.contact.name : null,
          lift: +c.lift.toFixed(4),
          groundY: c.groundY === null ? null : +c.groundY.toFixed(4),
          restGroundY: +c.restGroundY.toFixed(4),
          rawY: +c.rawY.toFixed(4),
          solvedY: +c.solvedY.toFixed(4),
          targetWorldY: +ty.toFixed(4),
          appliedDeg: +c.appliedDeg.toFixed(2),
          grounded: c.grounded,
          footBottomY: c.footBottomY === null ? null : +c.footBottomY.toFixed(4),
          footBottomRestY: c.footBottomRestY === null ? null : +c.footBottomRestY.toFixed(4),
          toeTarget: c.toeTarget === null ? null : +c.toeTarget.toFixed(4),
          footErr: +c.footErr.toFixed(4),
          footCorrect: +c.footCorrect.toFixed(4),
          groundLevel: +c.groundLevel.toFixed(4),
          rotPitchDeg: +c.rotPitchDeg.toFixed(1),
          rotRollDeg: +c.rotRollDeg.toFixed(1),
          toeBottomY: c.toeBottomY === null ? null : +c.toeBottomY.toFixed(4),
          heelBottomY: c.heelBottomY === null ? null : +c.heelBottomY.toFixed(4),
          leftBottomY: c.leftBottomY === null ? null : +c.leftBottomY.toFixed(4),
          rightBottomY: c.rightBottomY === null ? null : +c.rightBottomY.toFixed(4),
        }
      }),
    }
  }
}
