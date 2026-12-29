import { createNameStore } from './settings/names'
import { readStudioConfig, writeStudioConfig } from './settings/config'
import { createFolderHistory, pickNativeFolder, type BrowseMode } from './settings/folders'
import {
  abs, checkSaveResponse, fetchLatestRelease, grantPath, probeSession, requiresSession,
  serverLocked, serverOk, studioJson, studioRequest, type LegacyConversion, type StudioStatus,
} from './api/studio'
import * as THREE from 'three'
import { GLTFLoader, type GLTF } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js'
import { gaussSmoothClip, isCubicSplineTrack, smoothClip } from './preview/anim-smooth'
import { readSpringSpec } from './preview/spring-bone'
import { createPetPhysics, type PetPhysics } from './preview/physics'
import { LegIK } from './preview/leg-ik'
import { advanceLegacySpringStartup, configureClipLoop, LEGACY_SPRING_STARTUP_STEP } from './preview/animation-playback'
import { HeadFinPreview } from './preview/head-fin-preview'
import { MotAudio, audioExtrasOf } from './preview/mot-audio'
import { releaseWorkshopGltf } from './preview/workshop-gltf'
import { prioritizeDamageSurfaces } from './preview/mhw-damage'
import { applyGroundClamp, groundClampTerrain } from './preview/ground-clamp'

/**
 * 动作工坊：浏览动作库（convert.py --export-motion-sets
 * 生成的 per-set GLB）、在真实模型上预览每个动作、并给动作起自定义名字。
 *
 * 启动方式：项目根目录 `python tools/motion_studio.py` —— 它起一个只监听
 * 127.0.0.1 的静态服务（供浏览器读 GLB）并提供 /api/names 读写
 * %APPDATA%/MH-studio/app_data/motion-names.json。
 * 命名映射保存为 {set#idx: 名字}，之后 convert.py --auto-named 重建模型时会
 * 把所有起过名字的动作按用户名字嵌入模型。
 *
 * 没有本地服务时（比如直接开 dist/motion.html）退化成 localStorage，
 * 方便纯前端调试。
 */

interface CatalogMotion {
  idx: number
  key: string
  frames: number
  secs: number
  loop: boolean
  channels: number
}
interface CatalogSet {
  set: string
  file: string
  lmt: string
  count: number
  motions: CatalogMotion[]
}
interface Catalog {
  model: string
  fps: number
  sets: CatalogSet[]
}
/** /api/glb-info 的返回（只读 GLB 头得出的产物统计） */
interface GlbInfo {
  ok: boolean
  path?: string
  bytes?: number
  meshes?: number
  primitives?: number
  nodes?: number
  materials?: number
  images?: number
  animations?: number
  animationNames?: string[]
  reason?: string
}

/** 把产物统计写到转换面板（转换完成后、预览任意 GLB 时都用） */
function renderGlbInfo(info: GlbInfo | null): void {
  const el = document.getElementById('cv-info')
  if (!el) return
  if (!info || !info.ok) {
    el.textContent = ''
    el.classList.remove('ok')
    return
  }
  const mb = ((info.bytes ?? 0) / 1048576).toFixed(1)
  // 只陈述文件事实，不要在这里写「不合并/原尺寸」之类的规则承诺：
  // 这个面板也会用来预览别的（可能是旧的合并版）GLB。
  el.textContent =
    `产物：${info.meshes ?? 0} 个部件 / ${info.primitives ?? 0} 个 primitive / ` +
    `${info.images ?? 0} 张贴图 / ${info.animations ?? 0} 个动作 / ${mb} MB`
  el.classList.add('ok')
}

const $ = <T extends HTMLElement>(id: string): T =>
  document.getElementById(id) as T
const inputEl = (id: string): HTMLInputElement => document.getElementById(id) as HTMLInputElement

function libraryPath(dir: string, file: string): string {
  return dir ? `${dir.replace(/[\\/]+$/, '')}/${file}` : file
}

function fileUrl(path: string): string {
  return serverOk ? abs(`api/file?path=${encodeURIComponent(path)}`) : abs(path)
}

async function readGlb(dir: string, file: string): Promise<ArrayBuffer> {
  const res = await fetch(fileUrl(libraryPath(dir, file)))
  if (!res.ok) throw new Error(`fetch ${dir}/${file}: ${res.status}`)
  return res.arrayBuffer()
}

async function readCatalog(dir: string): Promise<Catalog> {
  const res = await fetch(fileUrl(libraryPath(dir, 'catalog.json')))
  if (!res.ok) {
    throw new Error('读不到 catalog.json（先用 convert.py --export-motion-sets 生成动作库）')
  }
  return res.json()
}

function showLegacyConversionCapabilities(status: StudioStatus | null): void {
  const has = (operation: LegacyConversion): boolean => serverOk && status?.capabilities?.[operation] === true
  const sourceEntry = '请在项目根目录运行 python tools/motion_studio.py。'
  let unavailable = ''
  if (serverLocked) unavailable = '请用工坊启动地址重新建立会话。'
  else if (!serverOk) unavailable = '转换需要本地工坊服务。' + sourceEntry
  else if (!status?.capabilities) unavailable = '当前服务未报告转换能力。' + sourceEntry
  else if (status.runtime === 'packaged') unavailable = '当前打包版缺少此离线工具。' + sourceEntry

  const note = (id: string, message: string): void => {
    const el = $(id)
    el.textContent = message
    el.hidden = !message
  }
  const inspect = has('ctcInspect')
  const bake = has('ctcBake')
  $<HTMLButtonElement>('btn-ctc-inspect').disabled = !inspect
  $<HTMLButtonElement>('btn-ctc-bake').disabled = !bake
  note('ctc-capability', inspect && bake ? '' : unavailable || '源码工作区缺少 CTC 解析或烘焙工具。')

  const geometry = has('riseGeometry')
  const animation = has('riseAnimation')
  const physics = has('risePhysics')
  const motlist = inputEl('rise-motlist')
  const chain = inputEl('rise-physics')
  const rise = $<HTMLButtonElement>('btn-rise-convert')
  const refreshRise = (): void => {
    rise.disabled = !geometry || (!animation && Boolean(motlist.value.trim()))
      || (!physics && Boolean(chain.value.trim()))
  }
  motlist.addEventListener('input', refreshRise)
  chain.addEventListener('input', refreshRise)
  refreshRise()
  const missing = [!animation && '动作合并', !physics && '物理烘焙'].filter(Boolean).join('、')
  note('rise-capability', geometry
    ? (missing ? `当前服务缺少${missing}工具。清空对应输入可继续转换。` : '')
    : unavailable || '源码工作区缺少 Rise 几何转换工具。')
}

async function probeServer(): Promise<boolean> {
  showLegacyConversionCapabilities(await probeSession())
  return serverOk
}
async function riseDependencies(texRoot: string) {
  const game = (document.getElementById('mhr-game') as HTMLInputElement)?.value.trim()
  const out = (document.getElementById('mhr-extract') as HTMLInputElement)?.value.trim()
  if (!game || !out || !texRoot) return {}
  const norm = (v: string) => v.replace(/\\/g, '/').replace(/\/+$/, '').toLowerCase()
  const stm = norm(texRoot) + '/natives/stm'
  if (![norm(texRoot), stm].includes(norm(out))) return {}
  const dir = norm(out) === stm ? out : out.replace(/[\\/]+$/, '') + '/natives/STM'
  await grantPath(game, 'read-dir')
  await grantPath(dir, 'write-dir')
  return { riseGame: game, riseExtract: dir }
}
Object.assign(window, { studioGrantPath: grantPath, studioRequest, riseDependencies })

function showNameStatus(text: string, retry = false): void {
  $('names-status').textContent = text
  $('btn-retry-names').hidden = !retry
}

const { names, loadNames, saveNames, editName } = createNameStore(() => {
  const rename = inputEl('rename')
  if (selectedKey && document.activeElement !== rename) rename.value = names[selectedKey] ?? ''
  renderList()
}, showNameStatus)

function setStatus(text: string): void {
  $('status').textContent = text
}

// ---------------------------------------------------------------- three.js 场景

let renderer: THREE.WebGLRenderer
let scene: THREE.Scene
let camera: THREE.PerspectiveCamera
let controls: OrbitControls
let motionAudio: MotAudio | null = null
let motionAudioLoopDelta = 0
let motionAudioFrame: {
  action: THREE.AnimationAction
  token: number
  previousTime: number
  finished: boolean
} | null = null
let motionAudioFinishedAction: THREE.AnimationAction | null = null
let mixer: THREE.AnimationMixer | null = null
let modelRoot: THREE.Object3D | null = null
let splitSpine = false

// 分支脊柱的各段并非父子链。独立混合局部轨道会让胸、髋与脊柱分离。
function hasSplitSpine(model: THREE.Object3D): boolean {
  const root = model.getObjectByName('root')
  if (!root) return false
  const hip = root.getObjectByName('Hip')?.parent
  const chest = root.getObjectByName('Chest')?.parent
  return hip?.name === 'root_2' && hip.parent === root
    && chest?.name === 'root_1' && chest.parent === root
    && [0, 1, 2, 3].every(i => root.getObjectByName('Spine' + i)?.parent === root)
}
let activeModel: GLTF | null = null
let modelSelection = 0
const beginModelSelection = (): number => ++modelSelection
let currentAction: THREE.AnimationAction | null = null
let springStartup: { action: THREE.AnimationAction; remaining: number } | null = null
let currentKey: string | null = null
let loopOn = true
const clock = new THREE.Clock()
let frames = 0
/** HUD 性能窗口：每 0.5s 统计一次 fps 与「顿挫」帧数 */
let hudAcc = 0
let hudN = 0
let hudDts: number[] = []

/**
 * 顿挫 = 这一帧的 dt 超过窗口内中位数的 2.2 倍。
 */
function hudPerf(dt: number): void {
  if (!(dt > 0) || dt > 0.3) {
    // 窗口被切走 / 刚启动，这一帧不算
    hudAcc = 0
    hudN = 0
    hudDts = []
    return
  }
  hudAcc += dt
  hudN++
  hudDts.push(dt)
  if (hudAcc < 0.5) return
  const el = document.getElementById('hud-perf')
  if (el) {
    const sorted = hudDts.slice().sort((a, b) => a - b)
    const med = sorted[sorted.length >> 1] || 1 / 60
    const jank = hudDts.filter((d) => d > med * 2.2).length
    el.textContent = `${(hudN / hudAcc).toFixed(0)}fps · 顿挫 ${jank}/${hudN}`
  }
  hudAcc = 0
  hudN = 0
  hudDts = []
}
/** 已加载的动作 clip：key -> clip（含模型自带 + 各动作库 set） */
const clips = new Map<string, THREE.AnimationClip>()
/** 弹簧骨骼（物理）：模型带 scenes[0].extras.spring 时才有 */
let spring: PetPhysics | null = null
let headFins: HeadFinPreview | null = null
let headFinsReadyAt = 0
let studioPhysicsStrength = 1
/** 模型加载时的初始姿态（用于「复位」） */
const modelHome = {
  rot: new THREE.Euler(0, 0, 0),
  pos: new THREE.Vector3(0, 0, 0),
  scale: new THREE.Vector3(1, 1, 1),
  captured: false,
}
/** 当前预览模型的名字与它自带的动作名（左侧列表里单独一组） */
let currentModelLabel = ''
let currentModelAnims: string[] = []
/** 平滑后的 clip 缓存：只有真正被播放的动作才算（懒计算，避免加载时就卡住） */
const smoothedClips = new Map<string, THREE.AnimationClip>()

/**
 * 腿部 IK（2026-11-17 从 motion.ts 抽出为独立模块）。
 *
 * 这里只保留工坊侧的开关状态与 UI 联动；链发现、贴地高度自适应、CCD、
 * 脚锁、脚趾兜底都在 `LegIK` 类里（逐行从本文件搬过去，算法未改）。
 */
let legIK: LegIK | null = null

function bindIkControls(): void {
  const onCheck = (id: string, apply: (ik: LegIK, value: boolean) => void) => {
    inputEl(id)?.addEventListener('change', event => {
      if (legIK) apply(legIK, (event.currentTarget as HTMLInputElement).checked)
      syncIkControls()
    })
  }
  const onValue = (id: string, apply: (ik: LegIK, value: number) => void) => {
    inputEl(id)?.addEventListener('input', event => {
      if (legIK) apply(legIK, Number((event.currentTarget as HTMLInputElement).value))
      syncIkControls()
    })
  }
  onCheck('lv-ik-lockall', (ik, on) => ik.setLockAllFeet(on))
  onCheck('lv-ik-footfix', (ik, on) => ik.setFootFix(on))
  onCheck('lv-ik-toecontact', (ik, on) => { ik.toeContact = on })
  onCheck('lv-ik-rotlimit', (ik, on) => ik.setRotLimit(on))
  onValue('lv-ik-offset', (ik, cm) => ik.setGroundOffset(cm / 100))
  onValue('lv-ik-footrate', (ik, rate) => ik.setFootFixParams({ rate }))
  onValue('lv-ik-rotdeg', (ik, deg) => ik.setRotLimit(ik.rotLimitEnabled, deg, deg))
  onValue('lv-ik-foredeg', (ik, f) => {
    ik.foreFootPitchLimit = f < 0 ? null : f
    ik.foreFootRollLimit = ik.foreFootPitchLimit
  })
  onValue('lv-ik-hinddeg', (ik, h) => {
    ik.hindFootPitchLimit = h < 0 ? null : h
    ik.hindFootRollLimit = ik.hindFootPitchLimit
  })
  inputEl('lv-ik-enable')?.addEventListener('change', event => {
    legIKOn = (event.currentTarget as HTMLInputElement).checked
    ikUserOverride = true
    legIK?.setEnabled(legIKOn)
    syncIkControls()
  })
  $('lv-ik-lockrot')?.addEventListener('change', event => {
    legIK?.setLockRotOption((event.currentTarget as HTMLSelectElement).value)
    syncIkControls()
  })
  syncIkControls()
}

function syncIkControls(): void {
  const setCheck = (id: string, checked = false) => {
    const input = inputEl(id)
    if (!input) return
    input.disabled = !legIK
    input.checked = checked
  }
  const setValue = (id: string, value: number, output: string) => {
    const input = inputEl(id)
    if (!input) return
    input.disabled = !legIK
    input.value = String(value)
    const label = $(id + '-v')
    if (label) label.textContent = output
  }
  const ik = legIK
  setCheck('lv-ik-enable', legIKOn)
  setCheck('lv-ik-align', ik?.alignFoot)
  const oldAlignment = inputEl('lv-ik-align')
  if (oldAlignment) oldAlignment.disabled = true
  setCheck('lv-ik-lockall', ik?.lockAllFeet)
  setCheck('lv-ik-footfix', ik?.footFix)
  setCheck('lv-ik-toecontact', ik?.toeContact)
  setCheck('lv-ik-rotlimit', ik?.rotLimitEnabled)
  const cm = Math.round((ik?.groundOffset ?? 0) * 100)
  setValue('lv-ik-offset', cm, `${cm > 0 ? '+' : ''}${cm}cm`)
  const rate = ik?.footRate ?? 20
  setValue('lv-ik-footrate', rate, String(rate))
  const degrees = ik?.footPitchLimit ?? 30
  setValue('lv-ik-rotdeg', degrees, `${degrees}°`)
  for (const [id, deg] of [['lv-ik-foredeg', ik?.foreFootPitchLimit], ['lv-ik-hinddeg', ik?.hindFootPitchLimit]] as const) {
    setValue(id, deg ?? -1, deg == null ? '同全局' : `${deg}°`)
  }
  const lock = $<HTMLSelectElement>('lv-ik-lockrot')
  if (lock) {
    lock.disabled = !ik
    lock.value = ik?.lockRotOption ?? 'none'
  }
}

// ── A5 射线地形（2026-11-19）────────────────────────────────────
// 脚底贴地不再死贴 y=0：每只脚按自己的世界 XZ 向「地面/地形 mesh」打射线，
// 取命中点高度作为该脚的地面（LegIK.groundHeightAt 回调）。
// 现在打的是工坊的 ground 平面（y=-0.002，与旧行为差 2mm）；以后加载地形 glb 时
// 只要 mesh 名字含 ground/terrain/stage 就会自动纳入射线目标。
const groundHitMeshes: THREE.Mesh[] = []
const _groundRay = new THREE.Raycaster()
const _groundOrigin = new THREE.Vector3()
const _groundDown = new THREE.Vector3(0, -1, 0)

function refreshGroundHitMeshes(): void {
  groundHitMeshes.length = 0
  if (!scene) return
  scene.traverse((o) => {
    const m = o as THREE.Mesh
    if (!m.isMesh) return
    if (m.name === 'ground' || /ground|terrain|stage/i.test(m.name)) groundHitMeshes.push(m)
  })
}

/** A5：射线采样地面高度；没命中回退 0（与旧行为一致） */
function groundHeightAt(x: number, z: number): number {
  if (!groundHitMeshes.length) return 0
  _groundOrigin.set(x, 50, z)
  _groundRay.set(_groundOrigin, _groundDown)
  const hits = _groundRay.intersectObjects(groundHitMeshes, false)
  return hits.length ? hits[0].point.y : 0
}

// ── 2.4 每脚地面法线（2026-11-20）────────────────────────────────
// 斜坡/台阶上脚掌贴合坡面：命中面的法线（变换到世界、朝上）。平地时 = (0,1,0)，
// 与 P0-2 原「脚底法线 vs 世界 -Y」完全一致。
const _groundNormal = new THREE.Vector3(0, 1, 0)
const _groundNormalTmp = new THREE.Vector3()

function groundNormalAt(x: number, z: number): THREE.Vector3 | null {
  if (!groundHitMeshes.length) return null
  _groundOrigin.set(x, 50, z)
  _groundRay.set(_groundOrigin, _groundDown)
  const hits = _groundRay.intersectObjects(groundHitMeshes, false)
  if (!hits.length) return null
  const h = hits[0]
  if (!h.face || !h.object) return null
  _groundNormalTmp.copy(h.face.normal).transformDirection(h.object.matrixWorld)
  if (_groundNormalTmp.y < 0) _groundNormalTmp.negate()
  _groundNormal.copy(_groundNormalTmp).normalize()
  return _groundNormal
}

// ── 程序化地形（A5/2.4 的验收设施，2026-11-20）──────────────────
// 「生成起伏地形」= PlaneGeometry 顶点噪声位移，名字 terrain → 自动进 groundHitMeshes，
// 脚按地形高度采样、斜坡上脚掌贴合坡面。参数：幅度/频率/尺寸/种子（可自定义）。
let terrainMesh: THREE.Mesh | null = null
let terrainSeed = 1
let terrainSeq = 1
/** 平地 mesh / 网格线（地形开启时平地要隐藏；网格线可开关显示） */
let groundPlane: THREE.Mesh | null = null

// 只切换渲染，保留地形采样、碰撞和材质设置。
function syncGroundVisibility(): void {
  const enabled = document.querySelector<HTMLInputElement>('#lv-ground-visible')?.checked ?? false
  const visible = enabled && Number(document.querySelector<HTMLInputElement>('#lv-ground-alpha')?.value ?? 50) < 100
  if (groundPlane) groundPlane.visible = visible && !terrainMesh
  if (terrainMesh) terrainMesh.visible = visible
}
let gridHelper: THREE.GridHelper | null = null

function terrainParamValue(id: string, dflt: number): number {
  const el = document.getElementById(id) as HTMLInputElement | null
  return el ? Number(el.value) : dflt
}

/** 地面颜色（平地与起伏地形共用同一个取色器） */
function groundColorHex(): string {
  const el = document.getElementById('lv-terrain-color') as HTMLInputElement | null
  return el?.value || '#3c4356'
}

function buildTerrainGeometry(): THREE.PlaneGeometry {
  const amp = terrainParamValue('lv-terrain-amp', 0.4)
  const freq = terrainParamValue('lv-terrain-freq', 0.5)
  const size = terrainParamValue('lv-terrain-size', 60)
  const seg = Math.max(16, Math.min(128, Math.round(size / 0.9)))
  const geo = new THREE.PlaneGeometry(size, size, seg, seg)
  geo.rotateX(-Math.PI / 2)
  const pos = geo.attributes.position as THREE.BufferAttribute
  const s = terrainSeed
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i)
    const z = pos.getZ(i)
    // 三层平滑噪声叠加，幅度按 amp 缩放（0 = 平地）
    const h = (Math.sin(x * 0.25 * freq + s * 1.3) * 0.5
      + Math.sin(z * 0.33 * freq + 1.3 + s * 2.1) * 0.3
      + Math.sin((x + z) * 0.15 * freq + s * 0.7) * 0.2) * amp * 2
    pos.setY(i, h)
  }
  geo.computeVertexNormals()
  return geo
}

function addTerrainMesh(): void {
  const geo = buildTerrainGeometry()
  // 透明度跟随「地面透明度」滑杆（0 = 不透明，100 = 隐藏 → opacity 1-t）
  const alphaEl = document.getElementById('lv-ground-alpha') as HTMLInputElement | null
  const t = alphaEl ? Number(alphaEl.value) / 100 : 0.5
  const color = new THREE.Color(groundColorHex())
  const mat = new THREE.MeshStandardMaterial({
    color,
    roughness: 1,
    metalness: 0,
    transparent: true,
    opacity: 1 - t,
    side: THREE.DoubleSide,
    depthWrite: false,
  })
  terrainMesh = new THREE.Mesh(geo, mat)
  terrainMesh.name = 'terrain'
  terrainMesh.renderOrder = -1
  scene.add(terrainMesh)
  syncGroundVisibility()
}

/** 地形已生成时按当前参数重建（滑杆/种子变化时调用） */
function rebuildTerrain(): void {
  if (!terrainMesh) return
  scene.remove(terrainMesh)
  terrainMesh.geometry.dispose()
  ;(terrainMesh.material as THREE.Material).dispose()
  terrainMesh = null
  addTerrainMesh()
  refreshGroundHitMeshes()
  syncGroundClampTerrain()
}

/** 把地形参数同步给毛发地面钳制（ground-clamp 共享 uniform）——毛发与地形有碰撞 */
function syncGroundClampTerrain(): void {
  groundClampTerrain.on.value = terrainMesh ? 1 : 0
  if (terrainMesh) {
    groundClampTerrain.amp.value = terrainParamValue('lv-terrain-amp', 0.4)
    groundClampTerrain.freq.value = terrainParamValue('lv-terrain-freq', 0.5)
    groundClampTerrain.seed.value = terrainSeed
  }
}

function toggleTerrain(): void {
  if (!scene) return
  if (terrainMesh) {
    scene.remove(terrainMesh)
    terrainMesh.geometry.dispose()
    ;(terrainMesh.material as THREE.Material).dispose()
    terrainMesh = null
    syncGroundVisibility()
  } else {
    addTerrainMesh()
  }
  refreshGroundHitMeshes()
  syncGroundClampTerrain()
  const btn = document.getElementById('btn-terrain')
  if (btn) btn.textContent = terrainMesh ? '恢复平地' : '生成起伏地形'
  console.log('[studio] 地形:', terrainMesh ? '起伏地形已生成' : '已移除',
    terrainMesh ? `amp=${terrainParamValue('lv-terrain-amp', 0.4)} freq=${terrainParamValue('lv-terrain-freq', 0.5)} size=${terrainParamValue('lv-terrain-size', 60)} seed=${terrainSeed}` : '')
}

/**
 * UI 整理（2026-11-20）：把「实时参数」面板里混在一起的控件按前缀分到折叠分组
 * （脚部 IK / 地面·地形 / 物理 / 材质），各分类默认折叠。
 * 只移动 DOM 节点、不改控件 id 与绑定，所以所有现有逻辑不受影响。
 */
function reorganizeLivePanel(): void {
  const live = document.getElementById('live')
  if (!live) return
  const first = live.querySelector('details.lv-sec') as HTMLDetailsElement | null
  if (!first || first.dataset.organized === '1') return
  first.dataset.organized = '1'
  const makeSec = (title: string): HTMLDetailsElement => {
    const d = document.createElement('details')
    d.className = 'lv-sec'
    const s = document.createElement('summary')
    s.textContent = title
    d.appendChild(s)
    return d
  }
  const ikSec = makeSec('脚部 IK')
  const groundSec = makeSec('地面 / 地形')
  const physSec = makeSec('物理')
  const matSec = first
  const sum = matSec.querySelector('summary')
  if (sum) sum.textContent = '材质'
  const parent = matSec.parentElement
  if (parent) {
    parent.insertBefore(ikSec, matSec)
    parent.insertBefore(groundSec, ikSec.nextSibling)
    parent.insertBefore(physSec, groundSec.nextSibling)
  }
  for (const kid of Array.from(matSec.children)) {
    const el = kid as HTMLElement
    if (el.tagName === 'SUMMARY') continue
    const ids = Array.from(el.querySelectorAll('input,select,button'))
      .map((x) => (x as HTMLElement).id)
      .filter(Boolean)
    const id0 = ids[0] ?? ''
    let target: HTMLDetailsElement | null = null
    if (/^lv-ik-/.test(id0)) target = ikSec
    else if (/^(lv-ground-alpha|lv-ground-visible|btn-terrain|lv-terrain-|lv-grid)/.test(id0)) target = groundSec
    else if (/^lv-spring/.test(id0) || id0 === 'lv-hair-clamp') target = physSec
    if (target) target.appendChild(el)
  }
  console.log('[studio] 实时参数面板已分组：脚部 IK / 地面·地形 / 物理 / 材质')
}
/** IK 总开关（调试接口 __studioIKSet 用：A/B 对比 IK 前后） */
/** 默认关闭：部分 Wilds 模型根骨在模型中间/脚底不共面，先看原始动作最安全。 */
let legIKOn = false
/** 钉地（把浮空/蜷着的腿拉到贴地高度；代价是抬脚被压平） */
let ikGroundLock = true
/** 脚锁原位（只锁后腿；前肢链短，锁死会拧肩/肘） */
let ikFootLock = false
/** 用户手动改过 IK 开关后，自动判断不再覆盖（重新加载模型时恢复自动） */
let ikUserOverride = false

/** 实时面板里的「动画平滑」σ（毫秒）；元素不存在时按 0 处理 */
function liveSigma(): number {
  const el = document.getElementById('lv-smooth') as HTMLInputElement | null
  return el ? Number(el.value) || 0 : 0
}

function playbackCacheKey(key: string, level = smoothLevel(), sigma = liveSigma()): string {
  return `${key}#${level}#${sigma}`
}

function clipForPlayback(key: string): THREE.AnimationClip | undefined {
  const raw = clips.get(key)
  if (!raw) return undefined
  const level = smoothLevel()
  const sigma = liveSigma()
  const ck = playbackCacheKey(key, level, sigma)
  let s = smoothedClips.get(ck)
  if (!s) {
    if (level === 0) {
      s = raw
    } else if (level === 2) {
      // 强：连三次样条轨道一起重采样 + 低通。曲线本身已经够顺，但源数据里有
      // 单帧急转（颈骨 9°/帧那种），只有重采样才能把它抹平。
      // 采样率必须高于屏幕刷新率，否则 60fps 的采样网格会在
      // 高刷屏上显出「一档一档」的阶梯，反而更顿。
      s = smoothClip(raw, {
        fps: 120, tension: 0.5, smoothingPasses: 1, thresholdFrames: 2, includeCubic: true,
      })
    } else {
      s = smoothClip(raw, { tension: 0.35, smoothingPasses: 0, thresholdFrames: 3 })
    }
    // 实时面板的 σ 叠在（可能已重采样的）结果上：预览模型是 --anim-smooth-ms 0
    // 转出来的，这一步才是真正决定观感的平滑。
    if (sigma > 0) s = gaussSmoothClip(s, sigma)
    smoothedClips.set(ck, s)
  }
  return s
}

/** 0 = 原样（默认），1 = 弱，2 = 强；底部档位下拉已移除。 */
function smoothLevel(): number {
  const el = document.getElementById('smooth-level') as HTMLSelectElement | null
  return el ? Number(el.value) : 0
}

// ---------------------------------------------------------------- 摄像机漫游
// 预览界面的自由相机：WASD 在水平面内前后/左右平移（相对当前视线方向），空格上升，
// Shift 下降；左键拖拽原地转向。点视口右侧「漫游视角」按钮开启，再点一次切回原
// 摄像机视角（进入漫游时保存的位置/朝向/轨道目标会原样恢复）。
// 按键在「程序设置」里重映射，绑定随其它配置一起存进 motion-studio.json 的 roam-keys。

type RoamAction = 'forward' | 'back' | 'left' | 'right' | 'up' | 'down' | 'precise'
const ROAM_ACTIONS: readonly RoamAction[] = ['forward', 'back', 'left', 'right', 'up', 'down', 'precise']
const ROAM_ACTION_LABELS: Record<RoamAction, string> = {
  forward: '前进', back: '后退', left: '左移', right: '右移', up: '上升', down: '下降', precise: '精准慢速',
}
const ROAM_DEFAULT_KEYS: Record<RoamAction, string> = {
  forward: 'KeyW', back: 'KeyS', left: 'KeyA', right: 'KeyD', up: 'Space', down: 'ShiftLeft',
  precise: 'AltLeft',
}
const ROAM_KEYS_STORAGE = 'motion-roam-keys'
const ROAM_CONFIG_FIELD = 'roam-keys'
const ROAM_SETTINGS_FIELD = 'roam-settings'
const ROAM_SETTINGS_STORAGE = 'motion-roam-settings'
/** 漫游默认移动速度（场景单位/秒）：模型体量约 1~4 单位，2.6 走起来不飘 */
const ROAM_DEFAULT_SPEED = 2.6
const ROAM_MIN_SPEED = 0.5
const ROAM_MAX_SPEED = 10
/** 按住「精准慢速」键时的默认速度倍率：2.6 -> 0.65 单位/秒，方便微调机位 */
const ROAM_DEFAULT_SLOW_SCALE = 0.25
const ROAM_MIN_SLOW_SCALE = 0.05
const ROAM_MAX_SLOW_SCALE = 1
let roamSpeed = ROAM_DEFAULT_SPEED
let roamSlowScale = ROAM_DEFAULT_SLOW_SCALE
let roamSettingsSaveTimer = 0

// 启动自动检查更新（可在「程序设置」关闭）
const AUTO_UPDATE_FIELD = 'auto-update'
const AUTO_UPDATE_STORAGE = 'motion-auto-update'
let autoUpdateCheck = true

let roamKeys: Record<RoamAction, string> = { ...ROAM_DEFAULT_KEYS }
let roamEnabled = false
/** 程序设置里正在等待按键的绑定项（非 null 时键盘事件只用于捕获，不驱动移动） */
let roamBindingCapture: RoamAction | null = null
const roamPressed = new Set<string>()
const roamSaved = {
  pos: new THREE.Vector3(), quat: new THREE.Quaternion(), target: new THREE.Vector3(), valid: false,
}
let roamYaw = 0
let roamPitch = 0

// 视角焦距（FOV）与初始取景机位：重置相机位置 = 回到最近一次「适应视图」/载入模型时的机位
const CAM_DEFAULT_FOV = 38
const camHome = {
  pos: new THREE.Vector3(1.6, 1.2, 3.2),
  quat: new THREE.Quaternion(),
  target: new THREE.Vector3(0, 0, 0),
  valid: false,
}

function captureCameraHome(): void {
  if (!camera || !controls) return
  camHome.pos.copy(camera.position)
  camHome.quat.copy(camera.quaternion)
  camHome.target.copy(controls.target)
  camHome.valid = true
}

function resetCameraPosition(): void {
  if (!camera || !controls || !camHome.valid) return
  camera.position.copy(camHome.pos)
  camera.quaternion.copy(camHome.quat)
  controls.target.copy(camHome.target)
  if (roamEnabled) {
    // 漫游中重置：同步转向角，保持在漫游模式继续用键盘平移
    const euler = new THREE.Euler().setFromQuaternion(camera.quaternion, 'YXZ')
    roamYaw = euler.y
    roamPitch = euler.x
  } else {
    controls.update()
  }
  camera.updateMatrixWorld()
}

function setCameraFov(value: number): void {
  if (!camera) return
  const fov = Math.max(12, Math.min(100, Number.isFinite(value) ? value : CAM_DEFAULT_FOV))
  camera.fov = fov
  camera.updateProjectionMatrix()
  const slider = document.getElementById('cam-fov') as HTMLInputElement | null
  const rounded = Math.round(fov)
  if (slider && Number(slider.value) !== rounded) slider.value = String(rounded)
  const out = document.getElementById('cam-fov-v')
  if (out) out.textContent = `${rounded}°`
  const foldOut = document.getElementById('cam-fold-v')
  if (foldOut) foldOut.textContent = `${rounded}°`
}

function resetCameraFov(): void {
  setCameraFov(CAM_DEFAULT_FOV)
}

function bindCameraControls(): void {
  const fov = document.getElementById('cam-fov') as HTMLInputElement | null
  fov?.addEventListener('input', () => setCameraFov(Number(fov.value)))
  document.getElementById('btn-cam-reset')?.addEventListener('click', () => resetCameraPosition())
  document.getElementById('btn-fov-reset')?.addEventListener('click', () => resetCameraFov())
  const foldBtn = document.getElementById('btn-cam-fold') as HTMLButtonElement | null
  const panel = document.getElementById('cam-controls')
  const body = document.getElementById('cam-controls-body')
  const setFolded = (folded: boolean): void => {
    if (body) body.hidden = folded
    panel?.classList.toggle('collapsed', folded)
    if (foldBtn) {
      foldBtn.setAttribute('aria-expanded', folded ? 'false' : 'true')
      foldBtn.title = folded ? '展开焦距与相机重置设置' : '收起焦距与相机重置设置'
      const arrow = foldBtn.querySelector('.cam-fold-arrow')
      if (arrow) arrow.textContent = folded ? '▾' : '▴'
    }
  }
  foldBtn?.addEventListener('click', () => setFolded(!(body ? body.hidden : false)))
  setFolded(true)
  setCameraFov(camera ? camera.fov : CAM_DEFAULT_FOV)
}

function roamKeyLabel(code: string): string {
  if (!code) return '未绑定'
  const named: Record<string, string> = {
    Space: '空格', ShiftLeft: '左 Shift', ShiftRight: '右 Shift',
    ControlLeft: '左 Ctrl', ControlRight: '右 Ctrl', AltLeft: '左 Alt', AltRight: '右 Alt',
    ArrowUp: '↑', ArrowDown: '↓', ArrowLeft: '←', ArrowRight: '→',
    Enter: '回车', NumpadEnter: '小键盘回车', Escape: 'Esc', Tab: 'Tab', Backspace: '退格',
    CapsLock: 'CapsLock', Insert: 'Insert', Delete: 'Delete', Home: 'Home', End: 'End',
    PageUp: 'PageUp', PageDown: 'PageDown',
  }
  if (named[code]) return named[code]
  if (code.startsWith('Key')) return code.slice(3)
  if (code.startsWith('Digit')) return code.slice(5)
  if (code.startsWith('Numpad')) return `小键盘 ${code.slice(6)}`
  return code
}

/** 左右修饰键视为同一物理键：默认绑左 Shift 时右 Shift 也能下降 */
function roamCodeMatches(binding: string, code: string): boolean {
  if (binding === code) return true
  const pairs: Record<string, readonly [string, string]> = {
    Shift: ['ShiftLeft', 'ShiftRight'], Control: ['ControlLeft', 'ControlRight'], Alt: ['AltLeft', 'AltRight'],
  }
  for (const [prefix, [a, b]] of Object.entries(pairs)) {
    if (binding.startsWith(prefix) && code.startsWith(prefix)) {
      return (binding === a || binding === b) && (code === a || code === b)
    }
  }
  return false
}

function roamActionFor(code: string): RoamAction | null {
  for (const action of ROAM_ACTIONS) {
    if (roamCodeMatches(roamKeys[action], code)) return action
  }
  return null
}

function normalizeRoamKeys(raw: unknown): Record<RoamAction, string> | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const obj = raw as Record<string, unknown>
  const out: Partial<Record<RoamAction, string>> = {}
  const available = (code: string) =>
    !Object.values(out).some((bound) => roamCodeMatches(bound, code))
  // 先保留旧绑定。左右修饰键等价，新增的精准慢速不能抢占原来的移动键。
  for (const action of ROAM_ACTIONS) {
    const value = obj[action]
    if (typeof value === 'string' && value.trim() && value.length <= 40 && available(value)) {
      out[action] = value
    }
  }
  if (!Object.keys(out).length) return null
  // 优先给缺项分配自己的默认键，再用剩余默认键补齐冲突项。
  for (const action of ROAM_ACTIONS) {
    const code = ROAM_DEFAULT_KEYS[action]
    if (!out[action] && available(code)) out[action] = code
  }
  const fallback = ['ShiftLeft', 'KeyQ', 'KeyE', ...Object.values(ROAM_DEFAULT_KEYS)]
  for (const action of ROAM_ACTIONS) {
    if (!out[action]) out[action] = fallback.find(available)!
  }
  return out as Record<RoamAction, string>
}

function loadRoamKeys(configRaw?: unknown): void {
  let parsed: unknown = null
  if (typeof configRaw === 'string' && configRaw.trim()) {
    try { parsed = JSON.parse(configRaw) } catch { parsed = null }
  } else if (configRaw && typeof configRaw === 'object') {
    parsed = configRaw
  }
  if (!parsed) {
    try { parsed = JSON.parse(localStorage.getItem(ROAM_KEYS_STORAGE) || 'null') } catch { parsed = null }
  }
  const next = normalizeRoamKeys(parsed)
  if (next) roamKeys = next
  refreshRoamUi()
}

async function persistRoamKeys(): Promise<void> {
  try { localStorage.setItem(ROAM_KEYS_STORAGE, JSON.stringify(roamKeys)) } catch { /* 隐私模式忽略 */ }
  refreshRoamUi()
  if (!serverOk) return
  try {
    await writeStudioConfig({ [ROAM_CONFIG_FIELD]: JSON.stringify(roamKeys) })
  } catch (e) {
    setStatus(`漫游按键保存失败：${e instanceof Error ? e.message : String(e)}`)
  }
}

function normalizeRoamSettings(raw: unknown): { speed: number; slowScale: number } | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const obj = raw as Record<string, unknown>
  const speedNum = typeof obj.speed === 'number' ? obj.speed : NaN
  const slowNum = typeof obj.slowScale === 'number' ? obj.slowScale : NaN
  if (!Number.isFinite(speedNum) && !Number.isFinite(slowNum)) return null
  return {
    speed: Number.isFinite(speedNum)
      ? Math.max(ROAM_MIN_SPEED, Math.min(ROAM_MAX_SPEED, speedNum))
      : ROAM_DEFAULT_SPEED,
    slowScale: Number.isFinite(slowNum)
      ? Math.max(ROAM_MIN_SLOW_SCALE, Math.min(ROAM_MAX_SLOW_SCALE, slowNum))
      : ROAM_DEFAULT_SLOW_SCALE,
  }
}

function loadRoamSettings(configRaw?: unknown): void {
  let parsed: unknown = null
  if (typeof configRaw === 'string' && configRaw.trim()) {
    try { parsed = JSON.parse(configRaw) } catch { parsed = null }
  } else if (configRaw && typeof configRaw === 'object') {
    parsed = configRaw
  }
  if (!parsed) {
    try { parsed = JSON.parse(localStorage.getItem(ROAM_SETTINGS_STORAGE) || 'null') } catch { parsed = null }
  }
  const next = normalizeRoamSettings(parsed)
  if (next) {
    roamSpeed = next.speed
    roamSlowScale = next.slowScale
  }
  refreshRoamUi()
}

function schedulePersistRoamSettings(): void {
  window.clearTimeout(roamSettingsSaveTimer)
  roamSettingsSaveTimer = window.setTimeout(() => { void persistRoamSettings() }, 350)
}

async function persistRoamSettings(): Promise<void> {
  const payload = { speed: roamSpeed, slowScale: roamSlowScale }
  try { localStorage.setItem(ROAM_SETTINGS_STORAGE, JSON.stringify(payload)) } catch { /* 隐私模式忽略 */ }
  refreshRoamUi()
  if (!serverOk) return
  try {
    await writeStudioConfig({ [ROAM_SETTINGS_FIELD]: JSON.stringify(payload) })
  } catch (e) {
    setStatus(`漫游速度保存失败：${e instanceof Error ? e.message : String(e)}`)
  }
}

/** 漫游速度 / 精准倍率滑杆与折叠摘要的数值同步 */
function refreshRoamSettingsUi(): void {
  const speedEl = document.getElementById('roam-speed') as HTMLInputElement | null
  const speedWant = roamSpeed.toFixed(1)
  if (speedEl && speedEl.value !== speedWant) speedEl.value = speedWant
  const speedOut = document.getElementById('roam-speed-v')
  if (speedOut) speedOut.textContent = roamSpeed.toFixed(1)
  const slowEl = document.getElementById('roam-slow-scale') as HTMLInputElement | null
  const pct = Math.round(roamSlowScale * 100)
  if (slowEl && slowEl.value !== String(pct)) slowEl.value = String(pct)
  const slowOut = document.getElementById('roam-slow-scale-v')
  if (slowOut) slowOut.textContent = `${pct}%`
}

/** 启动时自动检查更新的开关（程序设置里持久化为 auto-update = 1 / 0） */
function loadAutoUpdateSetting(raw?: unknown): void {
  let value: unknown = raw
  if (value === undefined || value === null || value === '') {
    try { value = localStorage.getItem(AUTO_UPDATE_STORAGE) } catch { value = null }
  }
  if (typeof value === 'boolean') autoUpdateCheck = value
  else if (typeof value === 'string') autoUpdateCheck = !(value === '0' || value.toLowerCase() === 'false')
  const box = document.getElementById('auto-update-check') as HTMLInputElement | null
  if (box) box.checked = autoUpdateCheck
}

function refreshRoamUi(): void {
  const btn = document.getElementById('btn-roam') as HTMLButtonElement | null
  const slowLabel = roamKeyLabel(roamKeys.precise)
  const slowPct = Math.round(roamSlowScale * 100)
  if (btn) {
    btn.textContent = roamEnabled ? '漫游视角：开' : '漫游视角：关'
    btn.classList.toggle('on', roamEnabled)
    const keys = `${roamKeyLabel(roamKeys.forward)}${roamKeyLabel(roamKeys.left)}${roamKeyLabel(roamKeys.back)}${roamKeyLabel(roamKeys.right)}`
    btn.title = roamEnabled
      ? `漫游视角：${keys} 水平移动，${roamKeyLabel(roamKeys.up)} 上升，${roamKeyLabel(roamKeys.down)} 下降，按住 ${slowLabel} 慢速(${slowPct}%)，左键拖拽转向；点击切回原摄像机视角`
      : `摄像机漫游：${keys} 水平移动、${roamKeyLabel(roamKeys.up)} 上升、${roamKeyLabel(roamKeys.down)} 下降、按住 ${slowLabel} 慢速（可在「程序设置」重映射按键与速度）；点击切换漫游视角`
  }
  const hint = document.getElementById('roam-hint')
  if (hint) {
    hint.hidden = !roamEnabled
    hint.textContent = `漫游视角 · ${roamKeyLabel(roamKeys.forward)}${roamKeyLabel(roamKeys.left)}${roamKeyLabel(roamKeys.back)}${roamKeyLabel(roamKeys.right)} 水平移动 · ${roamKeyLabel(roamKeys.up)} 上升 · ${roamKeyLabel(roamKeys.down)} 下降 · 按住 ${slowLabel} 慢速(${slowPct}%) · 左键拖拽转向`
  }
  document.querySelectorAll<HTMLButtonElement>('[data-roam-action]').forEach((b) => {
    const action = b.dataset.roamAction as RoamAction
    if (!ROAM_ACTIONS.includes(action)) return
    const capturing = roamBindingCapture === action
    b.textContent = capturing ? '按下新按键…' : roamKeyLabel(roamKeys[action])
    b.classList.toggle('capturing', capturing)
  })
  refreshRoamSettingsUi()
}

function setRoamEnabled(on: boolean): void {
  if (on === roamEnabled) return
  if (on) {
    if (!camera || !controls) return
    roamSaved.pos.copy(camera.position)
    roamSaved.quat.copy(camera.quaternion)
    roamSaved.target.copy(controls.target)
    roamSaved.valid = true
    const euler = new THREE.Euler().setFromQuaternion(camera.quaternion, 'YXZ')
    roamYaw = euler.y
    roamPitch = euler.x
    roamPressed.clear()
    // 关闭 OrbitControls：它每帧 update() 会把相机拉回绕 target 的球面轨道，与平移打架
    controls.enabled = false
    roamEnabled = true
  } else {
    roamEnabled = false
    roamPressed.clear()
    if (controls) controls.enabled = true
    if (roamSaved.valid && camera && controls) {
      camera.position.copy(roamSaved.pos)
      camera.quaternion.copy(roamSaved.quat)
      controls.target.copy(roamSaved.target)
      controls.update()
    }
  }
  refreshRoamUi()
}

const roamForward = new THREE.Vector3()
const roamRight = new THREE.Vector3()
const roamMove = new THREE.Vector3()

/** 每帧按当前按键更新漫游相机：WASD 沿视线水平面平移，空格/Shift 沿世界竖直轴上下；按住精准键切换为慢速 */
function updateRoamCamera(dt: number): void {
  if (!roamEnabled || !camera) return
  let f = 0
  let r = 0
  let u = 0
  let precise = false
  for (const code of roamPressed) {
    const action = roamActionFor(code)
    if (action === 'forward') f += 1
    else if (action === 'back') f -= 1
    else if (action === 'right') r += 1
    else if (action === 'left') r -= 1
    else if (action === 'up') u += 1
    else if (action === 'down') u -= 1
    else if (action === 'precise') precise = true
  }
  if (!f && !r && !u) return
  camera.getWorldDirection(roamForward)
  roamForward.y = 0
  if (roamForward.lengthSq() < 1e-6) roamForward.set(0, 0, -1)
  else roamForward.normalize()
  roamRight.crossVectors(roamForward, camera.up).normalize()
  roamMove.set(0, 0, 0)
    .addScaledVector(roamForward, f)
    .addScaledVector(roamRight, r)
    .addScaledVector(camera.up, u)
  if (roamMove.lengthSq() > 1) roamMove.normalize()
  const speed = roamSpeed * (precise ? roamSlowScale : 1)
  camera.position.addScaledVector(roamMove, Math.max(0, Math.min(dt, 0.1)) * speed)
  camera.updateMatrixWorld()
}

function bindRoamControls(): void {
  const typingTarget = (target: EventTarget | null): boolean => {
    const el = target as HTMLElement | null
    if (!el) return false
    const tag = el.tagName
    return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || el.isContentEditable
  }
  const modalOpen = (): boolean => ['settings-modal', 'browse-modal', 'cv-name-modal'].some((id) => {
    const el = document.getElementById(id)
    return !!el && !el.hidden
  })
  const modifierBound = (prefix: string): boolean =>
    ROAM_ACTIONS.some((action) => roamKeys[action].startsWith(prefix))
  window.addEventListener('keydown', (e) => {
    if (!roamEnabled || roamBindingCapture || modalOpen() || typingTarget(e.target)) return
    const action = roamActionFor(e.code)
    if (!action) return
    // 保留 Ctrl/Meta 系统快捷键（除非该修饰键本身被绑定为漫游按键，例如把精准慢速绑到 Ctrl）
    if ((e.ctrlKey && !modifierBound('Control')) || (e.metaKey && !modifierBound('Meta'))) return
    // 空格/方向键/Alt 会触发页面滚动或浏览器菜单，漫游时拦截
    if (e.code === 'Space' || e.code.startsWith('Arrow') || e.code.startsWith('Alt')) e.preventDefault()
    roamPressed.add(e.code)
  })
  window.addEventListener('keyup', (e) => { roamPressed.delete(e.code) })
  window.addEventListener('blur', () => roamPressed.clear())
  document.addEventListener('visibilitychange', () => { if (document.hidden) roamPressed.clear() })
  document.getElementById('btn-roam')?.addEventListener('click', () => setRoamEnabled(!roamEnabled))
  refreshRoamUi()
}

function initScene(container: HTMLElement): void {
  ;(window as unknown as { __dbg?: unknown }).__dbg = true
  renderer = new THREE.WebGLRenderer({ antialias: true })
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
  renderer.setClearColor(0x20202c)
  // Wilds 的 ALBD 本身偏亮（米白），叠加多光源后容易过曝发白。
  // ACES 压缩高光，观感更接近 Blender 的 Cycles 基准渲染。
  renderer.toneMapping = THREE.ACESFilmicToneMapping
  renderer.toneMappingExposure = 0.78
  container.appendChild(renderer.domElement)

  scene = new THREE.Scene()
  camera = new THREE.PerspectiveCamera(38, 1, 0.01, 200)
  camera.position.set(1.6, 1.2, 3.2)

  controls = new OrbitControls(camera, renderer.domElement)
  controls.enableDamping = true
  controls.update()
  captureCameraHome()

  // ---- 拖拽模式：旋转模型 / 旋转相机 ----
  //
  // 默认「模型」模式：左键拖拽旋转模型本身。SpringBone 靠父骨旋转惯性给子骨冲量，
  // 只有模型真的在转，毛发/鳍/尾巴才会甩起来（转相机时模型没动，物理没反应）。
  // 但只从一个角度观察很难用，所以再给一个「相机」模式：标准 OrbitControls
  // （左键旋转视角 / 右键平移 / 滚轮缩放），操作与 glTF Viewer、Sketchfab 一致。
  // 切换：右上角「拖拽: 模型/相机」按钮，或 Tab 键。
  let dragMode: 'model' | 'camera' = 'camera'
  const applyDragMode = (): void => {
    controls.enableRotate = dragMode === 'camera'
    controls.enablePan = true
    const btn = document.getElementById('btn-rotate-mode')
    if (btn) {
      btn.textContent = dragMode === 'model' ? '拖拽: 模型' : '拖拽: 相机'
      btn.classList.toggle('camera', dragMode === 'camera')
      btn.title = dragMode === 'model'
        ? '左键拖拽=旋转模型（物理需要）；点击或按 Tab 切到旋转相机'
        : '左键拖拽=旋转视角，右键拖拽=平移，滚轮=缩放；点击或按 Tab 切回旋转模型'
    }
  }
  const toggleDragMode = (): void => {
    dragMode = dragMode === 'model' ? 'camera' : 'model'
    applyDragMode()
  }
  applyDragMode()

  // 模型模式下的左键拖拽 → 转模型
  {
    const dom = renderer.domElement
    let dragging = false
    let lastX = 0
    let lastY = 0
    dom.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 || !modelRoot || dragMode !== 'model' || roamEnabled) return
      dragging = true
      lastX = e.clientX
      lastY = e.clientY
      try { dom.setPointerCapture(e.pointerId) } catch { /* ignore */ }
    })
    dom.addEventListener('pointermove', (e) => {
      if (!dragging || !modelRoot) return
      const dx = e.clientX - lastX
      const dy = e.clientY - lastY
      lastX = e.clientX
      lastY = e.clientY
      modelRoot.rotateY(dx * 0.01)
      modelRoot.rotateX(dy * 0.006)
    })
    const endDrag = (e: PointerEvent): void => {
      dragging = false
      try { dom.releasePointerCapture(e.pointerId) } catch { /* ignore */ }
    }
    dom.addEventListener('pointerup', endDrag)
    dom.addEventListener('pointercancel', endDrag)
  }

  // 漫游视角：左键拖拽原地转向（只改朝向，不移动；位置由键盘平移）。OrbitControls 此时已禁用。
  {
    const dom = renderer.domElement
    let looking = false
    let lastX = 0
    let lastY = 0
    dom.addEventListener('pointerdown', (e) => {
      if (!roamEnabled || e.button !== 0) return
      looking = true
      lastX = e.clientX
      lastY = e.clientY
      try { dom.setPointerCapture(e.pointerId) } catch { /* ignore */ }
    })
    dom.addEventListener('pointermove', (e) => {
      if (!looking || !roamEnabled) return
      const dx = e.clientX - lastX
      const dy = e.clientY - lastY
      lastX = e.clientX
      lastY = e.clientY
      roamYaw -= dx * 0.0025
      roamPitch = Math.max(-1.45, Math.min(1.45, roamPitch - dy * 0.0025))
      camera.quaternion.setFromEuler(new THREE.Euler(roamPitch, roamYaw, 0, 'YXZ'))
    })
    const endLook = (e: PointerEvent): void => {
      looking = false
      try { dom.releasePointerCapture(e.pointerId) } catch { /* ignore */ }
    }
    dom.addEventListener('pointerup', endLook)
    dom.addEventListener('pointercancel', endLook)
  }

  // 切换按钮 + Tab 键
  {
    document.getElementById('btn-rotate-mode')?.addEventListener('click', toggleDragMode)
    window.addEventListener('keydown', (e) => {
      const t = e.target as HTMLElement | null
      if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA')) return
      if (e.key === 'Tab') {
        e.preventDefault()
        toggleDragMode()
      }
    })
  }
  // 调试/截图接口：读当前拖拽模式、切到指定模式
  ;(window as unknown as Record<string, unknown>).__studioDragMode = (m?: string) => {
    if (m === 'model' || m === 'camera') {
      dragMode = m
      applyDragMode()
    }
    return { mode: dragMode, orbitRotate: controls.enableRotate }
  }

  /** 把模型恢复到刚加载时的位姿，并清掉物理残留 */
  function resetModelTransform(): void {
    if (!modelRoot) return
    if (modelHome.captured) {
      modelRoot.rotation.copy(modelHome.rot)
      modelRoot.position.copy(modelHome.pos)
      modelRoot.scale.copy(modelHome.scale)
    } else {
      modelRoot.rotation.set(0, 0, 0)
      modelRoot.position.set(0, 0, 0)
      modelRoot.scale.set(1, 1, 1)
    }
    modelRoot.updateMatrixWorld(true)
    headFins?.reset()
    spring?.reset()
    hudFile('模型已复位（旋转/位置已还原）')
  }

  // 复位按钮 + R 键
  {
    const rb = document.getElementById('btn-reset')
    rb?.addEventListener('click', () => resetModelTransform())
    window.addEventListener('keydown', (e) => {
      const t = e.target as HTMLElement | null
      if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA')) return
      if (e.key === 'r' || e.key === 'R') {
        resetModelTransform()
      }
    })
  }

  const hemi = new THREE.HemisphereLight(0xdfe8ff, 0x33303e, 0.75)
  scene.add(hemi)
  const key = new THREE.DirectionalLight(0xffffff, 1.15)
  key.position.set(2, 3, 2.5)
  scene.add(key)
  const fill = new THREE.DirectionalLight(0xbcd4ff, 0.35)
  fill.position.set(-2.5, 1.2, -1.5)
  scene.add(fill)

  // 金属材质（MHW RMT）没有 IBL 会死黑
  const pmrem = new THREE.PMREMGenerator(renderer)
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture
  scene.environmentIntensity = 0.5
  pmrem.dispose()

  // 地面平面：GridHelper 只有线，没有面 —— 脚踩在网格上的投影看不出「是不是
  // 真的贴地」（悬空 5cm 和 10cm 在等距网格上完全一样）。这里补一块 y=0 的
  // 半透明实体面，所有动作都以它为贴地基线，侧视/俯视都能直接看出穿地或悬空。
  //
  // 细节：
  //  - 尺寸 80×80，与地面网格一致：覆盖完整预览视野，可看清远处/尾部的落点；
  //  - 放在 y=-0.002（略低于网格线）并用 depthWrite=false + 先渲染，
  //    避免与 y=0 的 GridHelper 共面 z-fighting，网格仍清晰可见；
  //  - 双面渲染：相机可以转到地面下方看（观察者习惯性会绕到底下检查贴地）；
  //  - name='ground'：截图脚本/调试接口按名字找它。
  const ground = new THREE.Mesh(
    new THREE.PlaneGeometry(80, 80),
    new THREE.MeshBasicMaterial({
      color: 0x3c4356,
      transparent: true,
      opacity: 0.5,
      side: THREE.DoubleSide,
      depthWrite: false,
    }),
  )
  ground.rotation.x = -Math.PI / 2
  ground.position.y = -0.002
  ground.name = 'ground'
  ground.renderOrder = -1
  scene.add(ground)
  groundPlane = ground

  document.getElementById('lv-ground-visible')?.addEventListener('change', syncGroundVisibility)

  // 地面显示开关独立于透明度，反复开关保留当前透明度。
  {
    const el = document.getElementById('lv-ground-alpha') as HTMLInputElement | null
    const out = document.getElementById('lv-ground-alpha-v')
    const mat = ground.material as THREE.MeshBasicMaterial
    const apply = (): void => {
      // 语义：滑块是「透明度」——0 = 完全不透明（看得见地面），100 = 完全透明（隐藏）
      const t = el ? Number(el.value) / 100 : 0.5
      mat.opacity = 1 - t
      // 始终 transparent：否则 opacity=1 时 transparent=false，配合 depthWrite=false
      // 会出现「地面明明不透明却能透过看模型」的怪现象（用户反馈）。
      mat.transparent = true
      syncGroundVisibility()
      mat.needsUpdate = true
      // 地形材质跟随「地面透明度」（2026-11-21 用户要求）：滑杆对地形同样生效
      if (terrainMesh) {
        const tm = terrainMesh.material as THREE.MeshStandardMaterial
        tm.opacity = 1 - t
        tm.transparent = true
        tm.depthWrite = false
        tm.needsUpdate = true
      }
      if (out) out.textContent = `${Math.round(t * 100)}%`
    }
    if (el) {
      el.addEventListener('input', apply)
      apply()
    }
  }

  // 地形生成按钮（A5 射线测试，2026-11-20）
  document.getElementById('btn-terrain')?.addEventListener('click', () => toggleTerrain())
  // 地形参数（幅度/频率/尺寸/种子）：已生成地形时滑动即重建
  {
    const bind = (id: string, out: string, fmt: (v: number) => string): void => {
      const el = document.getElementById(id) as HTMLInputElement | null
      const o = document.getElementById(out)
      const apply = (): void => {
        if (el && o) o.textContent = fmt(Number(el.value))
        rebuildTerrain()
      }
      el?.addEventListener('input', apply)
      if (el && o) o.textContent = fmt(Number(el.value))
    }
    bind('lv-terrain-amp', 'lv-terrain-amp-v', (v) => `${v.toFixed(2)}m`)
    bind('lv-terrain-freq', 'lv-terrain-freq-v', (v) => v.toFixed(2))
    bind('lv-terrain-size', 'lv-terrain-size-v', (v) => `${Math.round(v)}m`)
    const seedBtn = document.getElementById('btn-terrain-seed') as HTMLButtonElement | null
    seedBtn?.addEventListener('click', () => {
      terrainSeed = (terrainSeq++ % 97) + 1
      if (seedBtn) seedBtn.textContent = `换种子 ${terrainSeed}`
      rebuildTerrain()
    })
    // 地面颜色：平地与起伏地形统一生效（改色实时更新材质，不需要重建几何）
    const colorEl = document.getElementById('lv-terrain-color') as HTMLInputElement | null
    const applyGroundColor = (): void => {
      const c = new THREE.Color(groundColorHex())
      ;(ground.material as THREE.MeshBasicMaterial).color.copy(c)
      if (terrainMesh) {
        (terrainMesh.material as THREE.MeshStandardMaterial).color.copy(c)
      }
    }
    colorEl?.addEventListener('input', applyGroundColor)
    applyGroundColor()
  }
  // UI 整理：实时参数面板按分类折叠（脚部 IK / 地面·地形 / 物理 / 材质）
  reorganizeLivePanel()

  const grid = new THREE.GridHelper(80, 80, 0x3c3c52, 0x2a2a3c)
  scene.add(grid)
  gridHelper = grid
  // 网格线显示开关
  {
    const el = document.getElementById('lv-grid') as HTMLInputElement | null
    const toggle = document.getElementById('btn-grid-toggle') as HTMLButtonElement | null
    const apply = (): void => {
      const on = el ? el.checked : true
      if (gridHelper) gridHelper.visible = on
      if (toggle) {
        toggle.textContent = `网格：${on ? '开' : '关'}`
        toggle.classList.toggle('off', !on)
      }
    }
    el?.addEventListener('change', apply)
    toggle?.addEventListener('click', () => {
      if (!el) return
      el.checked = !el.checked
      el.dispatchEvent(new Event('change'))
    })
    apply()
  }

  const resize = (): void => {
    const w = container.clientWidth || 1
    const h = container.clientHeight || 1
    renderer.setSize(w, h, false)
    camera.aspect = w / h
    camera.updateProjectionMatrix()
  }
  new ResizeObserver(resize).observe(container)
  resize()
  bindRoamControls()
  bindCameraControls()
  // 调试句柄
  ;(window as unknown as Record<string, unknown>).__studio = { scene, camera, controls, renderer }
}

/**
 * 骨骼位置包围盒。SkinnedMesh 的几何包围盒是「绑定姿势」的（冰咒龙绑定时
 * 翅膀全展开，宽 26 单位），播放 idle 后翅膀收拢 —— 按几何取景会拉得极远、
 * 模型缩成一小团。骨骼位置反映真实姿势（膜只比骨骼边缘多出一圈），用它取景。
 */
function boneBox(bones: THREE.Object3D[], out: THREE.Box3): THREE.Box3 {
  out.makeEmpty()
  const v = new THREE.Vector3()
  for (const b of bones) {
    b.getWorldPosition(v)
    out.expandByPoint(v)
  }
  return out
}

function frameModel(clip?: THREE.AnimationClip | null): void {
  // 重新取景会重设相机位置/目标：先退出漫游（不需要恢复旧机位，下面直接覆盖）
  if (roamEnabled) setRoamEnabled(false)
  if (!modelRoot || !mixer) return
  const bones: THREE.Object3D[] = []
  modelRoot.traverse((o) => {
    if ((o as THREE.Bone).isBone) bones.push(o)
  })
  if (!bones.length) bones.push(modelRoot)

  const box = new THREE.Box3()
  const step = new THREE.Box3()
  const samples = clip ? [0, 0.3, 0.6, 0.9] : [0]
  const target = clip ?? null
  const wasPlaying = currentAction?.isRunning() ?? false
  if (target) {
    const probe = mixer.clipAction(target)
    probe.play()
    for (const f of samples) {
      mixer.setTime(f * target.duration)
      modelRoot.updateMatrixWorld(true)
      box.union(boneBox(bones, step))
    }
    probe.stop()
    if (currentAction && wasPlaying) currentAction.play()
    if (currentAction) motionAudio?.seek(currentAction.time)
  } else {
    modelRoot.updateMatrixWorld(true)
    boneBox(bones, box)
  }
  // 骨骼 bbox 只覆盖身体/尾巴，翅膀、冰甲、披风可能远在其外；
  // 只按骨骼取景会把相机放进取景框内部（看到内壁）。并上网格几何的 bbox。
  // 注意：skinned mesh 不能用 setFromObject（依赖骨骼状态），直接看 geometry.boundingBox。
  const meshBox = new THREE.Box3()
  modelRoot.updateMatrixWorld(true)
  modelRoot.traverse((o) => {
    const mm = o as THREE.Mesh
    if (mm.isMesh && mm.geometry) {
      mm.geometry.computeBoundingBox()
      const bb = mm.geometry.boundingBox
      if (bb) meshBox.union(bb.clone().applyMatrix4(mm.matrixWorld))
    }
  })
  if (!meshBox.isEmpty()) box.union(meshBox)
  console.log('[studio] frame bones empty=', box.isEmpty(),
    JSON.stringify(box.min.toArray().map((v) => +v.toFixed(2))),
    JSON.stringify(box.max.toArray().map((v) => +v.toFixed(2))))
  if (box.isEmpty()) return

  // 膜/尾尖比骨骼多出一圈，留 12% 余量
  const size = box.getSize(new THREE.Vector3())
  box.expandByVector(size.clone().multiplyScalar(0.12))
  const center = box.getCenter(new THREE.Vector3())
  const fs = box.getSize(new THREE.Vector3())
  const fovY = (camera.fov * Math.PI) / 180
  const fovX = 2 * Math.atan(Math.tan(fovY / 2) * Math.max(camera.aspect, 0.1))
  const dist = Math.max(
    (fs.y * 0.62) / Math.tan(fovY / 2),
    (Math.max(fs.x, fs.z) * 0.62) / Math.tan(fovX / 2),
    0.5,
  )
  controls.target.copy(center)
  camera.position
    .copy(center)
    .add(new THREE.Vector3(dist * 0.45, fs.y * 0.18, dist * 0.85).normalize().multiplyScalar(dist))
  controls.update()
  captureCameraHome()
  console.log('[studio] cam=', JSON.stringify(camera.position.toArray().map((v) => +v.toFixed(2))),
    'target=', JSON.stringify(controls.target.toArray().map((v) => +v.toFixed(2))),
    'dist=', +dist.toFixed(1))
}

const loader = new GLTFLoader()

/**
 * 把「有动画的骨骼名」交给弹簧系统。
 *
 * 弹簧里有两类关节：有动画的做延迟跟随，**没有动画的走物理**（MHW 的尾尖
 * B147~B150 在 lmt 里没有关键帧，只能靠物理甩）。不告诉它哪些骨骼有动画，
 * 尾尖就会一直停在绑定姿势 —— 尾巴像根棍子。
 */
function clipBoneNames(clip: THREE.AnimationClip | null | undefined): Set<string> {
  const names = new Set<string>()
  if (!clip) return names
  for (const tr of clip.tracks) {
    const i = tr.name.lastIndexOf('.')
    if (i > 0) names.add(tr.name.slice(0, i))
  }
  return names
}

/**
 * 按**当前动作**告诉弹簧哪些骨骼有动画。
 *
 * 不能用所有动作的并集：只要某个动作（比如 sleep）给尾尖 K 了帧，并集就会把
 * 尾尖判成「有动画」，于是这个动作里尾尖就没人驱动了（物理被跳过）→ 尾巴僵死。
 */
function syncSpringAnimated(clip?: THREE.AnimationClip | null): void {
  if (!spring) return
  const previewRotations = new Map<string, THREE.Quaternion>()
  if (spring.solver === 'chain2' && clip && clip.duration > 0) {
    for (const track of clip.tracks) {
      // Jaw itself drives the mouth animation. Only the named soft-tissue
      // branches may use their single rotation key as a physics base.
      const match = /^([LR]_(?:Jaw[1-3]|Head_Beard[12])_\d{2})\.quaternion$/.exec(track.name)
      if (!match || track.times.length !== 1 || track.values.length !== 4
        || clip.tracks.some(other => other !== track && other.name === track.name)) continue
      const base = new THREE.Quaternion().fromArray(track.values)
      const norm = base.lengthSq()
      if (norm > 0 && Number.isFinite(norm)) previewRotations.set(match[1]!, base.normalize())
    }
  }
  // 泡狐待机的下巴附属骨和胡须只有单帧姿势，随动只在工坊预览启用。
  const followFur = !!clip && clip.duration > 0 && clip.name.startsWith('em0082_')
  spring.setAnimatedNames(clipBoneNames(clip), previewRotations, clip?.name === 'em0082_00_003_Loop', followFur)
}

// ------------------------------------------------------------ 载入自证 HUD

/**
 * 视口左上角的「载入自证」：文件名 / 动作数 / 当前动作的关键帧密度 / fps·顿挫。
 *
 * 为什么要这个：改了十几轮转换参数，工坊配置里 `model` 一直指向老文件，
 * 显示效果当然「和原模型几乎无差别」。界面上看不出在播哪一份，就没法排查。
 */
function hudFile(text: string, missing: string[] = []): void {
  const el = document.getElementById('hud-file')
  if (el) el.textContent = text
  const summary = document.getElementById('hud-summary')
  if (summary) {
    summary.textContent = text === '未载入' ? '模型信息' : `模型信息 · ${text}`
    summary.title = missing.length ? '缺少底色贴图的材质\n' + missing.join('\n') : ''
    if (missing.length) summary.textContent += ` · ${missing.length} 个材质缺底色贴图`
  }
}

/**
 * 关键帧密度是最直接的版本指纹：烘焙版每帧一个关键帧（≈16.7ms @60fps），
 * 稀疏版几十到几百毫秒；CUBICSPLINE 单独标出来。
 */
function hudClip(clip: THREE.AnimationClip | null | undefined): void {
  const el = document.getElementById('hud-key')
  const box = document.getElementById('hud')
  if (!el || !box) return
  if (!clip) {
    el.textContent = '—'
    box.classList.remove('warn')
    return
  }
  let n = 0
  let sparse = 0
  let cubic = 0
  // ⚠️ 只统计「真的在动」的轨道：glTF 会把常量通道导成 2 个关键帧，
  // 直接平均会让冰呪.glb（224 条常量通道）显示成「间距 888ms」，看着像稀疏文件。
  const gaps: number[] = []
  for (const tr of clip.tracks) {
    if (tr.times.length < 6) continue
    const gap = (tr.times[tr.times.length - 1] - tr.times[0]) / (tr.times.length - 1)
    n++
    gaps.push(gap)
    if (gap > 0.1) sparse++
    if (isCubicSplineTrack(tr)) cubic++
  }
  if (!n) {
    el.textContent = `${clip.name} · 无动态轨道`
    return
  }
  gaps.sort((a, b) => a - b)
  const ms = gaps[gaps.length >> 1] * 1000
  const kind = cubic > n * 0.5 ? '曲线 CUBICSPLINE' : ms <= 50 ? '逐帧' : '稀疏'
  el.textContent = `${clip.name} · ${kind} · 中间间距 ${ms.toFixed(0)}ms`
    + ` · 动态轨道 ${n}${sparse ? `（稀疏 ${sparse}）` : ''}`
  box.classList.toggle('warn', ms > 60)
}

/** 把一个已解析的 glTF 挂到场景里（动作库模型与单文件预览共用） */
function adoptModel(gltf: GLTF, label: string): void {
  motionAudio?.dispose()
  motionAudio = null
  playClipToken++
  if (modelRoot) {
    scene.remove(modelRoot)
    mixer?.stopAllAction()
    mixer?.uncacheRoot(modelRoot)
  }
  mixer = null
  currentAction = null
  motionAudioFinishedAction = null
  currentKey = null
  spring?.dispose()
  spring = null
  headFins = null
  springStartup = null
  legIK = null
  if (activeModel) releaseWorkshopGltf(activeModel, gltf, scene.environment)
  activeModel = gltf
  modelRoot = gltf.scene
  splitSpine = hasSplitSpine(modelRoot)
  prioritizeDamageSurfaces(modelRoot)
  // 记住初始姿态，供「复位」使用
  modelHome.rot.copy(modelRoot.rotation)
  modelHome.pos.copy(modelRoot.position)
  modelHome.scale.copy(modelRoot.scale)
  modelHome.captured = true
  // 纹理各向异性过滤：Wilds 的贴图 UV 岛屿边缘是硬边（游戏原始 ALBD 如此），
  // 默认 anisotropy=1 时斜角表面会出现明显锯齿（Blender 因 Cycles 多采样而平滑）。
  // 这里把所有贴图开到硬件上限，且确保 mipmap 开启。
  const maxAniso = renderer.capabilities.getMaxAnisotropy()
  let texCount = 0
  const missingColors = new Set<string>()
  modelRoot.traverse((o) => {
    const m = o as THREE.Mesh
    if (m.isMesh) m.frustumCulled = false // 蒙皮网格包围球按绑定姿势算，动作姿势会被误剔除
    const mats = (o as THREE.Mesh).material
    if (!mats) return
    const list = Array.isArray(mats) ? mats : [mats]
    for (const mat of list) {
      // 特效/眼部透明层修复（2026-11-19，078 反馈「眼部透明部分导成白模」）：
      // BLEND + 白色 + 无 baseColor 贴图的材质（eye_lens / tear /
      // cornea / eyeline）在 three 里会被渲染成白色半透明覆盖层。这些在游戏里是
      // 「内部发光/透明叠加」，改成加色混合 + 不写深度即可去掉白模。
      {
        const sm = mat as THREE.MeshStandardMaterial
        const smName = sm.name || ''
        if (sm.userData.mhwsMissingBaseColor) missingColors.add(smName)
        // Keep the mesh and skin intact. Part visibility updates operate on
        // objects, so suppress only this material, including on shared meshes.
        const volume = sm.userData.mhwsVolumeEmission
        const legacyVolume = !volume && sm.transparent && !sm.map && !sm.emissiveMap
          && Math.abs(sm.opacity - 0.06) < 1e-5 && sm.color.getHex() === 0xffffff
          && /(?:^|_)Fake_?InnerEmit(?:_|$)|^Mat_[LR]_GuardianLight$|^ch07_901_0230_core$|^ch07_902_0160_fakeemi$/i.test(smName)
        if (legacyVolume || /(?:^|[\\/])Simple_VolumeBlend_Emit_ViewOffset\.mmtr$/i.test(volume?.mmtr ?? '')) {
          sm.visible = false
          continue
        }
        if (sm.userData.riseFurCoat || (sm.userData.riseFurComb && sm.userData.riseFurShell)) {
          // 两面共享顺毛法线。毛卡弯折时随朝向翻转法线会产生整块暗斑。
          sm.customProgramCacheKey = () => 'riseFurComb'
          sm.onBeforeCompile = shader => {
            shader.fragmentShader = shader.fragmentShader.replace(
              '#include <normal_fragment_begin>',
              '#include <normal_fragment_begin>\n#ifdef DOUBLE_SIDED\nnormal *= faceDirection;\n#endif',
            )
          }
        }
        // Wilds uses ADD both for effects and for additional solid geometry.
        // The 160 blades and tentacles have opaque ATOS coverage. Preserve
        // the imported depth and surface settings, including authored emission.
        const solidPart = /^ch90_160_(?:0000|5000)_(?:(?:[LR]_U_)?Blade|[LR]_[UL]_Tentacles)_ADD$/i.test(smName)
        const hairCard = sm.alphaTest > 0 && /_(?:hair|feather[0-9]*)_ADD$/i.test(smName)
        const additiveOverlay = /_ADD$/i.test(smName) && !/fur/i.test(smName) && !solidPart && !hairCard
        if (sm.transparent && !sm.map
          && /eye_lens|tear|inneremit|cornea|eyeline/i.test(smName)) {
          sm.blending = THREE.AdditiveBlending
          sm.depthWrite = false
          sm.needsUpdate = true
        } else if (additiveOverlay || /^taralp_/i.test(smName)) {
          sm.blending = THREE.AdditiveBlending
          sm.depthWrite = false
          sm.needsUpdate = true
        }
        if (/^eye_cover$/i.test(smName)) {
          // 眼睑（eye_cover）：mdf 里是带 BaseAlphaMap 的透明遮罩，导出成了 OPAQUE
          // 白片（用户反馈「眼部白模」）。渲染层设成近乎透明，露出眼珠。
          sm.transparent = true
          sm.opacity = 0.12
          sm.depthWrite = false
          sm.needsUpdate = true
        }
        if (/^Fake_InnerEmit|^Slinger_Fake_InnerEmit/i.test(smName)) {
          // 带实际表面贴图等未命中体积判据的旧材质仍沿用原显示逻辑。
          sm.transparent = true
          sm.depthWrite = false
          sm.needsUpdate = true
        }
      }
      for (const key of Object.keys(mat)) {
        const v = (mat as unknown as Record<string, unknown>)[key]
        const t = v as THREE.Texture | undefined
        if (t && (t as THREE.Texture).isTexture) {
          t.anisotropy = maxAniso
          t.generateMipmaps = true
          t.minFilter = THREE.LinearMipmapLinearFilter
          t.magFilter = THREE.LinearFilter
          t.needsUpdate = true
          texCount++
        }
      }
    }
  })
  console.log('[studio] anisotropy=', maxAniso, 'textures=', texCount)
  scene.add(modelRoot)
  // Wilds 多层材质：glb 里 baseColor 是 ALBD 原图，ColorLayer 四层 + AO 在
  // material.extras.re_layers 里，这里用 onBeforeCompile 实时混合（不烘焙）
  // 毛发穿地（P1-#4）：Neck0/Tail1 这类动画骨主导的毛发顶点物理管不到，
  // 用顶点着色器把世界 Y 钳到地面以上（只对毛发网格；可离线验证不破坏别的材质）
  {
    const n = applyGroundClamp(modelRoot)
    if (n > 0) console.log('[studio] 毛发地面钳制已注入，材质数=', n)
    // 2026-11-24：钳制**默认关闭**（游戏不做这一步；该陷地的动作被硬抬会变怪）。
    // 用「毛发地面钳制」复选框控制（uniform 运行时切换，不需要重新加载模型）。
    const gc = groundClampTerrain.clampOn
    const cb = document.getElementById('lv-hair-clamp') as HTMLInputElement | null
    if (cb) {
      cb.checked = gc.value > 0.5
      cb.onchange = (): void => { gc.value = cb.checked ? 1 : 0 }
    }
  }
  applyReLayers(modelRoot)
  console.log('[studio] model added, sceneChildren=', scene.children.length,
    'mesh=', modelRoot.children.map((c) => c.type).join(','))
  const adoptedMixer = new THREE.AnimationMixer(modelRoot)
  mixer = adoptedMixer
  adoptedMixer.addEventListener('loop', ({ action, loopDelta }) => {
    if (mixer === adoptedMixer && action === currentAction) motionAudioLoopDelta += loopDelta
  })
  const audioRoot = modelRoot
  const embeddedAudio = MotAudio.fromExtras(audioExtrasOf(audioRoot))
  void (embeddedAudio ? Promise.resolve(embeddedAudio) : MotAudio.loadForClips(gltf.animations.map(c => c.name)))
    .then(audio => {
      if (modelRoot !== audioRoot) { audio?.dispose(); return }
      motionAudio = audio
      audio?.setClip(currentAction?.getClip().name ?? null)
    }).catch(error => {
      if (modelRoot === audioRoot) console.warn('[studio] 动作音频加载失败', error)
    })
  // 重新加载模型时恢复「自动 IK 判断」状态（用户手动覆盖只在当前模型内有效）
  ikUserOverride = false
  try {
    legIK = LegIK.create(modelRoot)
    // A5 射线地形：刷新地面 mesh 列表，并给 IK 接上「按 XZ 采样地面高度/法线」的回调
    refreshGroundHitMeshes()
    if (legIK) {
      legIK.groundHeightAt = groundHeightAt
      legIK.groundNormalAt = groundNormalAt
    }
    // 工坊侧的开关状态同步给类（真正执行 IK 的是 LegIK）
    legIK?.setEnabled(legIKOn)
    legIK?.setGroundLock(ikGroundLock)
    legIK?.setFootLock(ikFootLock)
  } catch (e) {
    console.warn('[studio] 腿部 IK 初始化失败，已跳过:', e)
    legIK = null
  }
  syncIkControls()
  adoptedMixer.addEventListener('finished', ({ action, direction }) => {
    if (mixer !== adoptedMixer || action !== currentAction) return
    const token = playClipToken
    const frame = motionAudioFrame
    if (frame?.action === action && frame.token === token && direction > 0 && action.getClip().duration > 0) {
      frame.finished = true
    }
    // 等 mixer.update 返回，再决定是否播放待机。
    queueMicrotask(() => {
      if (mixer !== adoptedMixer || currentAction !== action || token !== playClipToken) return
      if (!(action.getClip().duration > 0)) {
        $('btn-play').textContent = '播放'
        return
      }
      if (loopOn) return
      const keys = Array.from(clips.keys())
      const home = keys.find(k => /^em0082_00_/.test(k) && /_Loop$/.test(k))
        || keys.find(k => /_Loop$/.test(k))
      if (home && currentKey !== home) {
        setStatus(`播完，回待机 ${home}`)
        playClip(home, { keepOneShots: frame?.finished === true })
      } else {
        $('btn-play').textContent = '播放'
      }
    })
  })
  // 弹簧骨骼：模型里带 scenes[0].extras.spring 才有（convert.py --spring 自动写入）
  const springSpec = readSpringSpec(gltf as never)
  const finPreview = new HeadFinPreview(modelRoot, springSpec)
  if (finPreview.available) headFins = finPreview
  if (springSpec) {
    spring = createPetPhysics(modelRoot, springSpec)
    // 2026-11-24：物理「地面碰撞」默认关闭 —— 游戏自己不做这一步
    // （毛发/鳍该垂到地下时就垂），我们硬抬会把「该陷地」的动作撑离地面。
    // 需要「毛发不穿地」的展示场合由「lv-spring-ground」复选框手动开。
    spring.groundEnabled = false
    {
      const gcb = document.getElementById('lv-spring-ground') as HTMLInputElement | null
      if (gcb) {
        gcb.checked = spring.groundEnabled
        gcb.onchange = (): void => { if (spring) spring.groundEnabled = gcb.checked }
      }
    }
    console.log('[studio] spring chains=', spring.count)
  }
  const strengthInput = inputEl('lv-spring')
  const hasPhysicalJoints = (spring?.count ?? 0) > 0
  strengthInput.disabled = !hasPhysicalJoints && !headFins
  inputEl('lv-spring-ground').disabled = !hasPhysicalJoints
  const applyStrength = (): void => {
    const percent = strengthInput.valueAsNumber
    studioPhysicsStrength = percent / 100
    spring?.setStrength(studioPhysicsStrength)
    if (studioPhysicsStrength === 0) headFins?.reset()
    $('lv-spring-v').textContent = String(percent)
  }
  strengthInput.oninput = applyStrength
  applyStrength()
  for (const clip of gltf.animations) clips.set(clip.name, clip)
  // 动画切换下拉：多动画模型（如 泡狐_多动画）可以逐个试
  {
    const sel = document.getElementById('anim-pick') as HTMLSelectElement | null
    if (sel) {
      sel.innerHTML = ''
      if (gltf.animations.length === 0) {
        const o = document.createElement('option')
        o.value = ''
        o.textContent = '（无动画）'
        sel.appendChild(o)
      }
      gltf.animations.forEach((a, i) => {
        const o = document.createElement('option')
        o.value = a.name
        // 动作名直接来自 motlist（如 em0082_00_003_Loop），
        // _Loop 后缀表示循环动作 —— 标出来方便挑待机类动作。
        const isLoop = /_loop$/i.test(a.name)
        o.textContent = `${i + 1}. ${a.name}${isLoop ? '  🔁循环' : ''}  ${a.duration.toFixed(2)}s`
        sel.appendChild(o)
      })
      if (gltf.animations.length) sel.value = gltf.animations[0].name
      sel.onchange = () => {
        const key = sel.value || null
        if (key) playClip(key)
        else syncSpringAnimated(null)
      }
    }
  }
  syncSpringAnimated(gltf.animations[0])
  currentModelLabel = label
  currentModelAnims = gltf.animations.map((a) => a.name)
  $('empty-hint').style.display = 'none'
  // HTML 里这两个控件是 disabled 的，模型载入后必须解除，否则「暂停 / 速度」永远点不动
  ;($('btn-play') as HTMLButtonElement).disabled = false
  ;($('speed') as HTMLInputElement).disabled = false
  frameModel(gltf.animations[0] ?? null)
  setStatus(`${label} 已载入（自带 ${gltf.animations.length} 个动作）`)
  hudFile(`${label} · ${gltf.animations.length} 个动作`
    + (spring ? ` · 弹骨 ${spring.count} 链` : ' · 无弹骨'), [...missingColors])
  playClip(gltf.animations[0]?.name ?? null)
  renderList()
  // 实时参数面板：初值全部取自**模型里已有的值**（转换时从 .mrl3 读出来的
  // 金属度/粗糙度/透射，以及转换参数的叠加层浓度），不是另外编的默认值。
  collectMatSnaps()
  initLive()
  collectPartGroups()
  renderPartPanel()
}

/* ------------------------------------------------------------------ *
 * Wilds 多层材质（re_layers）：ALBD × ColorLayer_R/G/B/A × AO
 *
 * glb 里 baseColorTexture 只放 ALBD 原图，材质 extras 里带四层颜色/mask 贴图
 * 与 AO 贴图索引。这里用 onBeforeCompile 在 map_fragment 之后插入混合，
 * 复现 Blender 里 ch90_082_0000_Body_1001 的节点链：
 *   base = ALBD
 *   base = mix(base, base*CL_R, mask.R) ... 四层
 *   base *= 0.5*ao1 + 0.5*ao2
 * ------------------------------------------------------------------ */
interface ReLayerSpec {
  base: number
  layers: { ch: string; color: number[]; maskTex: number; channel: number }[]
  ao: number[]
  metallic: number
}

let reLayerStrength = 1.0
function applyReLayers(root: THREE.Object3D): void {
  const targets = new Map<THREE.MeshStandardMaterial, ReLayerSpec>()
  root.traverse(o => {
    const mesh = o as THREE.Mesh
    if (!mesh.isMesh) return
    for (const raw of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
      const mat = raw as THREE.MeshStandardMaterial
      const spec = (mat.userData as { re_layers?: ReLayerSpec } | undefined)?.re_layers
      if (spec?.layers?.length) targets.set(mat, spec)
    }
  })
  for (const [mat, spec] of targets) {
    // 贴图不再走 parser.getDependency（对部分索引会失败）：
    //   dirty（脏污层烘焙图）挂在 metalnessMap（metallicFactor=0 不影响渲染）
    //   HairOver 挂在 aoMap（aoMapIntensity=0，只借槽位加载）
    const std = mat as THREE.MeshStandardMaterial
    const dirty = std.metalnessMap ?? null
    const ho = std.aoMap ?? null
    if (!dirty && !ho) continue
    const uniforms = {
      reDirty: { value: dirty },
      reHoTex: { value: ho },
      reHasDirty: { value: dirty ? 1 : 0 },
      reHasHo: { value: ho ? 1 : 0 },
      // 脏污层（ColorLayer）总强度，工坊「脏污层」滑块实时改这个
      reLayerStrength: { value: reLayerStrength },
    }
    mat.userData.reUniforms = uniforms
    // 毛发这类 BLEND 材质：GLTFLoader 会设 transparent，但自定义 shader /
    // 实时参数面板可能把它覆盖掉 → 这里按 extras.reBlend 显式保证一次，
    // 否则 ATOS.R 里 68% 的透明区域会被渲染成实心块。
    const wantBlend = (spec as { reBlend?: boolean }).reBlend === true
    if (wantBlend) {
      // 毛发只有一层，BLEND 在半透明排序下容易看起来「实心」；
      // 改用 MASK 按 ATOS.R 切出毛丝（alphaCutoff 0.35），观感更接近毛发
      mat.transparent = false
      mat.alphaTest = 0.35
      mat.depthWrite = true
    }
    // HairOver 用 UV1：把 geometry 的 uv1 复制成自定义 attribute reUv1
    // 注意：同一个材质可能被多个 mesh 共用（Fur_1001 有 7 个），
    // 必须给「所有」使用该材质的 mesh 都设 reUv1 —— 只设第一个会让其余 mesh
    // 缺少 attribute，渲染出实心/异常的块
    if (ho) {
      let attached = 0
      root.traverse((o) => {
        const me = o as THREE.Mesh
        if (!me.isMesh) return
        const mats = Array.isArray(me.material) ? me.material : [me.material]
        if (!mats.includes(mat)) return
        const uv1 = me.geometry.getAttribute('uv1')
        if (uv1) {
          me.geometry.setAttribute('reUv1', uv1)
          attached++
        }
      })
      if (attached > 0) {
        mat.defines = { ...(mat.defines ?? {}), RE_UV1: '' }
      }
      console.log('[studio] reUv1 attached to', attached, 'meshes for', mat.name)
    }
    const prev = mat.onBeforeCompile.bind(mat)
    const prevKey = mat.customProgramCacheKey()
    mat.customProgramCacheKey = () => prevKey + '|reLayers'
    mat.onBeforeCompile = (shader, renderer) => {
      prev(shader, renderer)
      Object.assign(shader.uniforms, uniforms)
      shader.vertexShader = shader.vertexShader
        .replace('#include <common>', `#include <common>
#ifdef RE_UV1
attribute vec2 reUv1;
varying vec2 vReUv1;
#endif`)
        .replace('#include <begin_vertex>', `#include <begin_vertex>
#ifdef RE_UV1
vReUv1 = reUv1;
#endif`)
      shader.fragmentShader = shader.fragmentShader
        .replace('#include <common>', `#include <common>
uniform sampler2D reDirty;
uniform sampler2D reHoTex;
uniform float reHasDirty;
uniform float reHasHo;
uniform float reLayerStrength;
#ifdef RE_UV1
varying vec2 vReUv1;
#endif`)
        .replace('#include <map_fragment>', `#include <map_fragment>
{
  vec3 c = diffuseColor.rgb;
  // 脏污层：ALBD 与「ALBD×四层ColorLayer」两张烘焙图按强度混合
  if (reHasDirty > 0.5) {
    vec3 dirty = texture2D(reDirty, vMapUv).rgb;
    c = mix(c, dirty, reLayerStrength);
  }
  // HairOverMap：乘法染色，UV1 采样（与 Blender 的 UVMap2Node 一致）
  if (reHasHo > 0.5) {
#ifdef RE_UV1
    vec4 ho = texture2D(reHoTex, vReUv1);
    float a = ho.a;
    vec3 tint = ho.rgb / max(a, 0.001);
    c *= mix(vec3(1.0), tint, clamp(a, 0.0, 1.0));
#endif
  }
  diffuseColor.rgb = c;
}`)
    }
    mat.needsUpdate = true
  }
}

/* ------------------------------------------------------------------ *
 * 实时参数：直接改已加载模型的材质属性
 *
 * 为什么不「改参数→重新转换」：convert.py 里 Mod3.marshall() 解析 11 MB 的
 * mod3 要 18 秒，加贴图约 40 秒 —— 那不是实时预览，是每次去泡杯咖啡。
 * 所以几何/贴图只在「预览原模型」时生成一次，参数全在客户端改。
 * ------------------------------------------------------------------ */
/* ------------------------------------------------------------------ *
 * 部件显示：读 glTF extras 里的 visibleCondition
 *
 * mod3 的每个 mesh part 都带「什么时候显示」的条件（0 = 始终显示，90 = 眼皮，
 * 100+/200+ = 游戏按部位状态切换的组）。convert.py 已把它写进 node/mesh 的
 * extras，这里按组做开关；眼皮默认关闭（保持睁眼），可「眨眼预览」。
 * ------------------------------------------------------------------ */
interface PartGroup {
  vis: number
  lid: boolean
  broken: boolean
  alternate?: number
  objs: THREE.Object3D[]
}
let partGroups: PartGroup[] = []
const hiddenGroups = new Set<number>()
let breakLevel = 0
const BREAK_LABELS = ['正常', '显示损伤']

function setPartVisible(g: PartGroup, on: boolean): void {
  if (on) hiddenGroups.delete(g.vis)
  else hiddenGroups.add(g.vis)
  if (g.alternate !== undefined) {
    if (on) hiddenGroups.add(g.alternate)
    else hiddenGroups.delete(g.alternate)
  }
}

export function setBreakLevel(level: number): void {
  for (const g of partGroups) if (g.broken) setPartVisible(g, level >= 1)
  applyPartVisibility()
  renderPartPanel()
}

export function toggleBreak(): void {
  setBreakLevel(breakLevel === 1 ? 0 : 1)
}

function collectPartGroups(): void {
  partGroups = []
  hiddenGroups.clear()
  breakLevel = 0
  if (!modelRoot) return
  const byVis = new Map<number, PartGroup>()
  modelRoot.traverse((o) => {
    const ud = o.userData
    // Wilds exports predating node extras retained the group in the mesh name.
    const legacy = /^Group_(\d+)_Sub_\d+/.exec(o.name)
    const vis = Number(ud.visibleCondition ?? legacy?.[1])
    if (!Number.isInteger(vis) || vis < 0) return
    let g = byVis.get(vis)
    if (!g) {
      g = { vis, lid: false, broken: vis >= 200 && vis < 250, objs: [] }
      byVis.set(vis, g)
    }
    g.objs.push(o)
    if (ud.pet === 'eyelid' && vis > 0 && vis < 100) g.lid = true
    if (ud.breakPart === true && vis !== 0) g.broken = true
  })
  partGroups = Array.from(byVis.values()).sort((a, b) => a.vis - b.vis)
  // A separately exported break fragment has no intact state to switch to.
  if (partGroups.every(g => g.broken)) for (const g of partGroups) g.broken = false
  for (const g of partGroups) {
    if (g.lid || g.broken) hiddenGroups.add(g.vis)
    if (!g.broken) continue
    const other = byVis.get(g.objs[0].userData.intactGroup)
    if (!other || other.vis === 0 || other.broken || other.lid || other.alternate !== undefined) continue
    g.alternate = other.vis
    other.alternate = g.vis
  }
  applyPartVisibility()
}

function hasEmission(o: THREE.Object3D): boolean {
  const m = (o as THREE.Mesh).material
  return !!m && (Array.isArray(m) ? m : [m]).some(mat => !!mat.userData.mhwEmission)
}

function applyPartVisibility(): void {
  const solo = inputEl('lv-emit-solo').checked
  for (const g of partGroups) {
    for (const o of g.objs) o.visible = solo ? hasEmission(o) : !hiddenGroups.has(g.vis)
  }
}

function renderPartPanel(): void {
  const box = $('lv-parts')
  if (!box) return
  box.replaceChildren()
  const solo = inputEl('lv-emit-solo').checked
  const damage = partGroups.filter(g => g.broken)
  const active = damage.filter(g => !hiddenGroups.has(g.vis)).length
  breakLevel = !active ? 0 : active === damage.length ? 1 : 2
  const btn = $('lv-break') as HTMLButtonElement
  btn.disabled = !damage.length || solo
  btn.textContent = '破坏部位: ' + (BREAK_LABELS[breakLevel] ?? '部分')
  $('lv-parts-note').textContent = partGroups.length
    ? `${partGroups.length} 组 · 破损 ${active}/${damage.length}`
    : '无可切换的部件信息'
  for (const g of partGroups) {
    const row = document.createElement('label')
    row.className = 'lv-part'
    const cb = document.createElement('input')
    cb.type = 'checkbox'
    cb.disabled = solo
    cb.checked = g.objs.some(o => o.visible)
    const nm = document.createElement('span')
    nm.className = 'pn'
    const kind = g.lid ? '眼皮' : g.broken ? '破损' : g.alternate !== undefined ? '完整'
      : g.objs.some(hasEmission) ? '特殊发光层' : g.vis === 0 ? '主体' : '附加部件'
    nm.textContent = `${kind} ${g.vis}` + (g.alternate !== undefined ? ` ↔ ${g.alternate}` : '')
    row.title = g.objs.map(o => o.name + (o.userData.sourcePart != null ? ` · I${o.userData.sourcePart}` : '')).join('\n')
    const pv = document.createElement('span')
    pv.className = 'pv'
    pv.textContent = `${g.objs.length} 件`
    cb.addEventListener('change', () => {
      setPartVisible(g, cb.checked)
      applyPartVisibility()
      renderPartPanel()
    })
    row.append(cb, nm, pv)
    box.appendChild(row)
  }
}

function initEmissionPreview(): void {
  const box = $('lv-emission')
  const select = $('lv-emit-slot') as HTMLSelectElement
  const solo = inputEl('lv-emit-solo')
  solo.checked = false
  select.replaceChildren(new Option('静态材质', ''))
  const mats = matSnaps.filter(s => s.mat.userData.mhwEmission?.shader === 'CBMhMaterialEM105Local')
  box.hidden = !mats.length
  if (!mats.length) {
    select.onchange = solo.onchange = null
    return
  }
  const info = mats[0].mat.userData.mhwEmission
  const colors = Array.isArray(info.colors) ? info.colors : []
  for (const entry of colors) {
    if (!Number.isInteger(entry?.slot) || typeof entry.rgba !== 'string' || !/^[a-f\d]{8}$/i.test(entry.rgba)) continue
    const rgb = '#' + entry.rgba.slice(0, 6)
    select.add(new Option(`TIML ${entry.slot} · ${rgb.toUpperCase()}`, rgb))
  }
  $('lv-emit-note').textContent = select.options.length > 1
    ? '源文件发光色预览，亮度为近似值。可单独查看内部部件。'
    : '未读取到匹配的发光轨道。请检查同名 .timl 文件。'
  const applyEmission = () => {
    for (const { mat } of mats) {
      if (mat.userData.mhwEmission.target === info.target) mat.emissive?.set(select.value || '#000000')
    }
  }
  select.onchange = applyEmission
  solo.onchange = () => {
    applyPartVisibility()
    renderPartPanel()
  }
  applyEmission()
}

let blinkTimer = 0
function blinkPreview(): void {
  const lid = partGroups.find((g) => g.lid)
  if (!lid) return
  const hidden = hiddenGroups.has(lid.vis)
  for (const o of lid.objs) o.visible = true
  window.clearTimeout(blinkTimer)
  blinkTimer = window.setTimeout(() => {
    for (const o of lid.objs) o.visible = !hidden
  }, 150)
}

interface MatSnap {
  mat: THREE.MeshStandardMaterial
  isOverlay: boolean
  metal: number
  rough: number
  nrm: number
  normalYSign: number
  opacity: number
  trans: number | null
  side: THREE.Side
}
let matSnaps: MatSnap[] = []
const furEdge = { value: 0.5 }
const showFurLocks = { value: false }

function installFurEdge(mat: THREE.MeshStandardMaterial): void {
  if (mat.userData.riseFurCoat && renderer.getContext().getContextAttributes()?.antialias) {
    // Resolve overlapping cards per sample instead of blending every rear layer.
    mat.alphaToCoverage = true
    mat.depthWrite = true
    mat.blending = THREE.NoBlending
  }
  const previous = mat.onBeforeCompile.bind(mat)
  const key = mat.customProgramCacheKey()
  mat.customProgramCacheKey = () => key + (mat.userData.riseFurFade ? '|em071Fade' : mat.userData.riseFurCoat ? '|em071Coat' :
    mat.userData.riseFurCarrier ? '|em071Carrier' : '|em071FurEdge')
  mat.onBeforeCompile = (shader, renderer) => {
    previous(shader, renderer)
    shader.uniforms.uFurEdge = furEdge
    if (mat.userData.riseFurCarrier) {
      // 抑制底片的整片镜面亮带，关闭毛束时恢复原材质。
      shader.uniforms.uShowFurLocks = showFurLocks
      shader.fragmentShader = 'uniform bool uShowFurLocks;\n' + shader.fragmentShader.replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
        if (uShowFurLocks) {
          roughnessFactor = max(roughnessFactor, 0.82);
          diffuseColor.rgb *= 0.60;
        }`,
      )
    }
    if (mat.userData.riseFurCoat) {
      // UV1 is local to each connected card, independent of atlas rotation.
      shader.vertexShader = '#ifndef USE_UV1\nattribute vec2 uv1;\n#endif\nvarying vec2 vCoat;\n' +
        shader.vertexShader.replace('#include <uv_vertex>', '#include <uv_vertex>\nvCoat = uv1;')
      shader.fragmentShader = 'uniform float uFurEdge;\nvarying vec2 vCoat;\n' + shader.fragmentShader.replace(
        '#include <alphatest_fragment>',
        `if (uFurEdge > 0.0) {
          float side = min(vCoat.x, 1.0 - vCoat.x);
          float edge = 1.0 - smoothstep(0.0, 0.18, side);
          // Vary the cut along the hair direction. Filter small tufts at distance.
          float x = vCoat.x * 43.0 + 0.52 * sin(5.0 * vCoat.y + 3.0 * vCoat.x);
          float footprint = fwidth(x);
          float tuft = fract(sin(dot(floor(vec2(x, x * 0.24)), vec2(12.9898,78.233))) * 43758.5453);
          tuft = mix(tuft, 0.5, smoothstep(0.45, 1.6, footprint));
          float tip = smoothstep(0.40 + tuft * 0.30, 1.04, vCoat.y);
          float cutoff = uFurEdge + (1.0 - uFurEdge) * (0.45 * edge + 0.45 * tip + 0.22 * (tuft - 0.5));
          float aa = clamp(fwidth(diffuseColor.a) * 0.5, 0.06, 0.22);
          diffuseColor.a *= smoothstep(cutoff - aa, cutoff + aa, diffuseColor.a);
          diffuseColor.a *= (1.0 - 0.86 * edge) * (1.0 - tip);
          ${mat.userData.riseFurFade ? `
          // Let the curved fibres carry the contour at grazing angles.
          float facing = abs(dot(normalize(vNormal), normalize(vViewPosition)));
          diffuseColor.a *= mix(0.58, 1.0, smoothstep(0.0, 0.35, facing));
          diffuseColor.a *= smoothstep(0.0, 0.08 + 0.12*tuft, vCoat.y);
          diffuseColor.a *= 1.0 - smoothstep(0.62 + 0.18*tuft, 1.0, vCoat.y);
          ` : ''}
          diffuseColor.rgb *= 0.83 + 0.34 * tuft;
          if (diffuseColor.a < 0.01) discard;
        }
        #include <alphatest_fragment>`,
      )
      return
    }
    // 在贴图过滤之后处理低透明度重叠，保留毛尖渐变。0 完全旁路。
    shader.fragmentShader = 'uniform float uFurEdge;\n' + shader.fragmentShader.replace(
      '#include <alphatest_fragment>',
      `if (uFurEdge > 0.0) {
        if (diffuseColor.a <= uFurEdge) discard;
        diffuseColor.a *= smoothstep(uFurEdge, 1.0, diffuseColor.a);
      }
      #include <alphatest_fragment>`,
    )
  }
}

let useMaterialPbrScales = false
const isOverlayMat = (name: string): boolean => {
  const n = (name || '').toLowerCase()
  return n.endsWith('_blendlayer') || n.endsWith('_icelayer')
}

function collectMatSnaps(): void {
  matSnaps = []
  useMaterialPbrScales = false
  const furRow = document.getElementById('lv-fur-row')
  const edgeRow = $('lv-fur-edge-row')
  edgeRow.style.display = 'none'
  const edgeMaterials = new Set<THREE.Material>()
  if (furRow) furRow.style.display = 'none'
  if (!modelRoot) return
  modelRoot.traverse((o) => {
    const m = o as THREE.Mesh
    if (!m.isMesh) return
    if (m.userData.pet === 'part' && Number.isInteger(m.userData.sourcePart)) useMaterialPbrScales = true
    const mats = Array.isArray(m.material) ? m.material : [m.material]
    for (const raw of mats) {
      const mat = raw as THREE.MeshStandardMaterial
      const phys = mat as THREE.MeshPhysicalMaterial
      if (mat.userData.risePackedNormal) useMaterialPbrScales = true
      // The dark dielectric wing relies on studio reflections for its flow.
      // Match the isolated plugin reference without changing scene lighting.
      if (mat.userData.riseWingNormal && scene.environment) {
        mat.envMap = scene.environment
        mat.envMapIntensity = 1.65
      }
      // Sorting the overlapping lock and coat bounds by camera distance
      // can swap entire layers on rotation. Resolve the textured coat last,
      // leaving fine strands visible through its cutouts and beyond the rim.
      if (mat.userData.riseFurCoat && /^em071_fur0[12]_coat$/i.test(mat.name)) {
        m.renderOrder = 1
      }
      if (mat.userData.riseFurComb && /^em071_fur02_locks$/i.test(mat.name)) {
        // Limit accumulated opacity where folded wing fans overlap.
        mat.opacity = Math.min(mat.opacity, 0.43)
      }
      if (furRow && mat.userData.riseFurShell) furRow.style.display = ''
      if (mat.transparent && mat.map && /^em071_fur0[12](_coat)?$/i.test(mat.name) && !edgeMaterials.has(mat)) {
        edgeMaterials.add(mat)
        installFurEdge(mat)
        edgeRow.style.display = ''
      }
      matSnaps.push({
        mat,
        isOverlay: isOverlayMat(mat.name),
        metal: typeof mat.metalness === 'number' ? mat.metalness : 1,
        rough: typeof mat.roughness === 'number' ? mat.roughness : 1,
        nrm: mat.normalScale ? mat.normalScale.x : 1,
        normalYSign: mat.normalScale?.y < 0 ? -1 : 1,
        opacity: typeof mat.opacity === 'number' ? mat.opacity : 1,
        trans: typeof phys.transmission === 'number' ? phys.transmission : null,
        side: mat.side,
      })
    }
  })
}

const setSlider = (id: string, v: number): void => {
  const el = document.getElementById(id) as HTMLInputElement | null
  if (!el) return
  el.value = String(v)
  const lab = document.getElementById(`${id}-v`)
  if (lab) lab.textContent = v.toFixed(2)
}

function initLive(): void {
  const panel = $('live')
  if (!matSnaps.length) {
    panel.hidden = true
    return
  }
  panel.hidden = false
  const overlays = matSnaps.filter((s) => s.isOverlay)
  const base = matSnaps.find((s) => !s.isOverlay) || matSnaps[0]
  const transMax = Math.max(0, ...matSnaps.map((s) => s.trans ?? 0))
  setSlider('lv-blend', overlays.length ? overlays[0].opacity : 0)
  setSlider('lv-normal', base.nrm)
  // MHW can start with a fake eye whose two coefficients are both zero.
  setSlider('lv-metal', useMaterialPbrScales ? 1 : base.metal)
  setSlider('lv-rough', useMaterialPbrScales ? 1 : base.rough)
  setSlider('lv-trans', 1)
  setSlider('lv-fur-edge', 0.5)
  furEdge.value = 0.5
  inputEl('lv-blend').disabled = overlays.length === 0
  inputEl('lv-trans').disabled = transMax <= 0.001
  ;(inputEl('lv-double') as HTMLInputElement).checked = base.side === THREE.DoubleSide
  // 动画平滑：预览模型是 --anim-smooth-ms 0 转出来的，这里的 σ 才是真正生效的那一步；
  // 初值跟转换面板上的一致，导出时也用它。
  const sm = inputEl('lv-smooth')
  const cvSmooth = Number(inputEl('cv-smooth').value)
  sm.value = String(Number.isFinite(cvSmooth) ? cvSmooth : 100)
  const smLab = document.getElementById('lv-smooth-v')
  if (smLab) smLab.textContent = Number(sm.value) <= 0 ? '关' : `${sm.value}ms`
  $('live-src').textContent = transMax > 0.001 ? `mrl3 · 透射 ${transMax.toFixed(2)}` : 'mrl3 参数'
  initEmissionPreview()
  applyLive()
}

function applyLive(): void {
  if (!modelRoot) return
  const blend = Number(inputEl('lv-blend').value)
  const nrm = Number(inputEl('lv-normal').value)
  const metal = Number(inputEl('lv-metal').value)
  const rough = Number(inputEl('lv-rough').value)
  const mul = Number(inputEl('lv-trans').value)
  const dbl = (inputEl('lv-double') as HTMLInputElement).checked
  const side = dbl ? THREE.DoubleSide : THREE.FrontSide
  showFurLocks.value = inputEl('lv-fur-shells').checked
  for (const s of matSnaps) {
    const mat = s.mat
    if (mat.userData.riseFurShell) mat.visible = inputEl('lv-fur-shells').checked
    if (mat.userData.riseFurCoverage) mat.vertexColors = showFurLocks.value
    if (mat.userData.riseFurCoat) mat.visible = showFurLocks.value
    if (mat.userData.riseFringeFallback) {
      mat.visible = !showFurLocks.value
      mat.opacity = mat.visible ? 1 : 0
    }
    if (s.isOverlay) {
      // 叠加层：baseColorFactor.a 是浓度上限，真实分布来自 COLOR_0
      mat.opacity = blend
      mat.transparent = blend < 1
      mat.depthWrite = false
    } else {
      // metalness / roughness 是 glTF 的乘数，会与 RMT 贴图相乘 —— 改它正好
      mat.metalness = useMaterialPbrScales || mat.userData.riseFurShell ? s.metal * metal : metal
      mat.roughness = useMaterialPbrScales ? s.rough * rough : rough
    }
    // Preserve GLTFLoader's tangent handedness for the verified Rise packed maps.
    if (mat.normalMap && (mat.userData.risePackedNormal || mat.userData.riseWingNormal)) mat.normalScale.set(nrm, s.normalYSign * nrm)
    else if (mat.normalMap) mat.normalScale.setScalar(mat.userData.riseFurCarrier && showFurLocks.value ? nrm * .3 : nrm)
    if (s.trans !== null) (mat as THREE.MeshPhysicalMaterial).transmission = s.trans * mul
    mat.side = side
    mat.needsUpdate = true
  }
}

/** MHW 直接传每个材质的相对倍率。其他模型沿用绝对值滑块。 */
function liveValues(): {
  blend: number
  normal: number
  metalScale: number
  roughScale: number
  transmissionScale: number
  doubleSided: boolean
  smoothMs: number
} {
  const base = matSnaps.find((s) => !s.isOverlay) || matSnaps[0]
  const metal = Number(inputEl('lv-metal').value)
  const rough = Number(inputEl('lv-rough').value)
  return {
    blend: Number(inputEl('lv-blend').value),
    normal: Number(inputEl('lv-normal').value),
    metalScale: useMaterialPbrScales ? metal : base && base.metal > 0.01 ? metal / base.metal : 1,
    roughScale: useMaterialPbrScales ? rough : base && base.rough > 0.01 ? rough / base.rough : 1,
    transmissionScale: Number(inputEl('lv-trans').value),
    doubleSided: (inputEl('lv-double') as HTMLInputElement).checked,
    smoothMs: Number(inputEl('lv-smooth').value),
  }
}

/** 预览模型放在动作库目录的上一级（…/motions/../em124.glb） */
function adoptSelection(gltf: GLTF, label: string, nextCatalog: Catalog | null, dir = ''): void {
  catalog = nextCatalog
  libraryFolder = dir
  loadedSets.clear()
  loadingSets.clear()
  collapsedSets.clear()
  clips.clear()
  smoothedClips.clear()
  selectedKey = null
  inputEl('rename').value = ''
  inputEl('rename').disabled = true
  $('btn-clear-name')?.setAttribute('disabled', '')
  $('sel-info').textContent = ''
  $('progress').textContent = ''
  $('btn-play').textContent = '播放'
  renderGlbInfo(null)
  adoptModel(gltf, label)
}

async function fetchGlbInfo(path: string): Promise<GlbInfo | null> {
  if (!serverOk) return null
  try {
    const res = await studioRequest(`api/glb-info?path=${encodeURIComponent(path)}`, { cache: 'no-store' })
    return res.ok ? await res.json() as GlbInfo : null
  } catch {
    return null
  }
}

function commitLoadedModel(
  selection: number, gltf: GLTF, label: string, info: Promise<GlbInfo | null>,
  nextCatalog: Catalog | null = null, dir = '',
): boolean {
  if (selection !== modelSelection) {
    releaseWorkshopGltf(gltf, activeModel)
    return false
  }
  adoptSelection(gltf, label, nextCatalog, dir)
  void info.then(result => {
    if (selection === modelSelection && activeModel === gltf) renderGlbInfo(result)
  })
  return true
}

type PreviewResult = { status: 'committed' | 'failed' | 'superseded'; selection: number }

async function previewGlb(path: string, selected = false, selection = beginModelSelection()): Promise<PreviewResult> {
  if (selection !== modelSelection) return { status: 'superseded', selection }
  const clean = path.trim()
  try {
    if (!clean) throw new Error('没有可预览的 GLB 路径')
    if (selected) await grantPath(clean, 'read-file')
    if (selection !== modelSelection) return { status: 'superseded', selection }
    setStatus('加载模型…（原尺寸贴图的 GLB 可能 80 MB 以上，稍等）')
    const info = fetchGlbInfo(clean)
    const res = await studioRequest(`api/file?path=${encodeURIComponent(clean)}`, { cache: 'no-store' })
    if (!res.ok) throw new Error(`HTTP ${res.status}`)
    const buf = await res.arrayBuffer()
    if (selection !== modelSelection) return { status: 'superseded', selection }
    const gltf = await loader.parseAsync(buf, '')
    const label = clean.split(/[\\/]/).pop() || clean
    return { status: commitLoadedModel(selection, gltf, label, info) ? 'committed' : 'superseded', selection }
  } catch (error) {
    if (selection !== modelSelection) return { status: 'superseded', selection }
    setStatus(`预览失败：${error instanceof Error ? error.message : String(error)}`)
    return { status: 'failed', selection }
  }
}

Object.assign(window, {
  studioBeginModelSelection: beginModelSelection,
  studioPreviewSelection: async (path: string, selection: number, clip?: string, rememberOutput = true) => {
    const result = await previewGlb(path, false, selection)
    if (result.status !== 'committed' || selection !== modelSelection) return false
    if (rememberOutput) inputEl('cv-out').value = path
    if (clip && clips.has(clip)) playClip(clip)
    return true
  },
})

let libraryFolder = ''
const loadedSets = new Set<CatalogSet>()
const loadingSets = new Map<CatalogSet, Promise<void>>()

function loadSet(set: CatalogSet): Promise<void> {
  if (!catalog?.sets.includes(set) || loadedSets.has(set)) return Promise.resolve()
  const pending = loadingSets.get(set)
  if (pending) return pending
  const selection = modelSelection
  const owner = activeModel
  const folder = libraryFolder
  const current = () => selection === modelSelection && owner === activeModel
  setStatus(`解析 ${set.set} …`)
  const task = (async () => {
    try {
      const buf = await readGlb(folder, set.file)
      if (!current()) return
      const gltf = await loader.parseAsync(buf, '')
      try {
        if (!current()) return
        for (const clip of gltf.animations) clips.set(clip.name, clip)
        smoothedClips.clear()
        loadedSets.add(set)
        collapsedSets.delete(set.set)
        setStatus(`${set.set}：${gltf.animations.length} 个动作`)
      } finally {
        releaseWorkshopGltf(gltf, activeModel)
      }
    } catch (error) {
      if (current()) setStatus(`载入 ${set.set} 失败：${error}`)
    } finally {
      loadingSets.delete(set)
      if (current()) renderList()
    }
  })()
  loadingSets.set(set, task)
  return task
}

// ---------------------------------------------------------------- 播放

/**
 * 按「是否循环 + 时长」决定过渡时长。
 *
 * 早先按动作名的组号（00/01/02…）分类，但查了 538 个动作的实际分布后
 * 发现组号不是类别 —— em0082_02 装了 353 个（66%），不可能是单一类别。
 *
 * 循环标志和时长是客观数据，依据更可靠：
 *   - 从循环进入单次：要跟手（快）
 *   - 单次回到循环：可以慢点收尾
 *   - 单次里的短促动作：过渡要更短，否则动作本身被过渡吃掉
 *
 * 数值已对齐**游戏实测**（2026-11-14，REFramework 读 TreeLayer）：
 *   motion:get_Layer():get_Item(0):get_InterpolationFrame() 采样到 10 / 15 / 20 帧，
 *   60fps 下分别是 0.167 / 0.250 / 0.333 秒。三档刚好对应下面三种切换。
 *   注意方法名不带数字后缀（get_Layer 而非 get_Layer3619，后者是 il2cpp dump 的编号）。
 */
function transitionSecFor(fromKey: string | null, toKey: string): number {
  const toLoop = toKey.endsWith('_Loop')
  const fromLoop = !!fromKey && fromKey.endsWith('_Loop')

  if (fromLoop && !toLoop) return 0.167  // 循环 → 单次：10 帧，响应快
  if (!fromLoop && toLoop) return 0.333  // 单次 → 循环：20 帧，收尾缓
  if (fromLoop && toLoop) return 0.250   // 循环之间：15 帧

  // 单次之间：按目标动作时长定，短动作不能被长过渡吃掉
  const clip = clipForPlayback(toKey)
  const dur = clip?.duration ?? 1
  if (dur < 1.0) return 0.08
  if (dur < 2.0) return 0.12
  return 0.20
}

/**
 * 从 clip 的脚踝旋转轨道估算「脚踝摆动量」（度）。
 *
 * 实测（2026-11-16，em0082）：
 *   站立待机 00_003_Loop：22~29°（脚几乎不动）
 *   行走     00_055_Loop：87~92°（抬脚/迈步）
 *   扑击     04_032     ：60~97°
 *
 * 用途：自动决定「腿部 IK 钉地 / 锁原地」是否启用 ——
 * 脚摆动大的动作钉地会把抬脚压平（行走变怪异），所以只在「脚几乎不动」的循环待机里开。
 */
function analyzeFootMotion(clip: THREE.AnimationClip): number {
  const feet = new Set(['L_Foot0', 'R_Foot0', 'L_Foot1', 'R_Foot1'])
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

/** 「脚踝摆动 < 该阈值」视为站立待机（可钉地/锁脚） */
const STANDING_FOOT_SWING_DEG = 45

/** 切动作的 token：fade 结束后的「重置学习」定时器用它防止旧定时器覆盖新动作 */
let playClipToken = 0

function playClip(key: string | null, audioOptions?: { keepOneShots?: boolean }): void {
  if (!mixer || !key) return
  // 2026-11-25：切动作时**恢复自动 IK 判断**。
  // 原来 ikUserOverride 一旦被用户手动调整就置 true，且只在「重新加载模型」时清——
  // 于是用户调过一次 IK 设置后，之后切的所有动作都沿用那套设置（不再按动作特性判断）。
  // 现在改为：手动覆盖只作用于当前动作，切动作即恢复自动。
  ikUserOverride = false
  const clip = clipForPlayback(key)
  if (!clip) {
    setStatus(`动作 ${key} 还没载入`)
    return
  }
  // 过渡时长按动作类别自适应：受击要立刻反馈（0.05s），
  // 待机之间要慢（0.3s）看不出接缝 —— 固定 0.35s 会让所有切换都一样迟钝。
  // 清理上一动作的 swing/速度/父骨历史，静态姿势不能继承旧物理偏转。
  headFins?.selectClip(clips.get(key) ?? clip)
  spring?.reset()
  const fade = splitSpine ? 0 : transitionSecFor(currentKey, key)
  headFinsReadyAt = mixer.time + fade
  if (splitSpine) mixer.stopAllAction()
  else currentAction?.fadeOut(fade)
  const action = mixer.clipAction(clip)
  action.reset()
  configureClipLoop(action, loopOn)
  if (splitSpine) action.setEffectiveWeight(1)
  else action.fadeIn(fade)
  action.play()
  syncSpringAnimated(clip)
  currentAction = action
  motionAudioFinishedAction = null
  springStartup = spring?.solver === 'spring' ? { action, remaining: LEGACY_SPRING_STARTUP_STEP } : null
  motionAudio?.setClip(clip.name, audioOptions)
  currentKey = key
  const clipPicker = document.getElementById('anim-pick') as HTMLSelectElement | null
  if (clipPicker && [...clipPicker.options].some(o => o.value === key)) clipPicker.value = key
  // 换动作时重新记录「脚锁原位」的基准（否则会沿用上一个动作记录的脚位）
  // 同时清空「贴地高度」的学习值：每个动作的着地高度不同，必须重新学。
  // ⚠️ fadeIn 期间动画权重从 0 渐变到 1，前几帧骨骼接近 rest（脚踝 ~0.19），
  // 这时学习会把 groundY 锁死在 rest 值 —— 之后 IK 把脚一路拉到地下（实测后足陷地，
  // HUD 显示 g=0.20 / s=0.29）。所以 fade 结束后再打开学习并重置。
  // 2026-11-24：告诉 IK 当前动作名 —— ikOffClips 里的动作（该陷地/肢体交叉的）
  // 会完全跳过 IK，否则被拉回地面会变怪。
  legIK?.setClipName(key)
  // 2026-11-24：fade 期间**关掉 IK**。
  // fadeIn 是「旧动作权重 1→0、新动作权重 0→1」的混合过程，骨骼姿势是二者插值。
  // 这时 IK 介入会跟着混合姿势拽脚 —— 看起来就是「切换动作残留上一个动作的 IK 扭曲」。
  // 等 fade 结束、姿势稳定后再开 IK 并重置状态。
  legIK?.setEnabled(false)
  legIK?.resetForClip()
  legIK?.setLearning(false)
  const fadeToken = ++playClipToken
  window.setTimeout(() => {
    if (fadeToken !== playClipToken) return
    legIK?.resetForClip()
    legIK?.setLearning(true)
    legIK?.setEnabled(legIKOn)
  }, fade * 1000 + 40)
  // 2026-11-16：按动作实际「脚踝摆动量」自动决定 IK 模式（不再固定钉地）：
  //   站立待机（Loop 且脚踝摆动 < 45°）→ 钉地 + 锁脚（四足原地不动、贴地）
  //   行走/跑步（脚踝摆动大）→ 只防穿地、不锁脚（否则抬脚被压平、动作怪异）
  //   单次动作（扑击/受击）→ 只防穿地
  const footSwing = analyzeFootMotion(clip)
  const standing = /_Loop$/i.test(key) && footSwing < STANDING_FOOT_SWING_DEG
  if (!ikUserOverride) {
    ikGroundLock = standing
    ikFootLock = standing
    legIK?.setGroundLock(ikGroundLock)
    legIK?.setFootLock(ikFootLock)
    // 待机时四足都锁原位：只锁后腿时前腿会随待机动画漂移 0.27~0.31m（2026-11-20 实测），
    // 锁四足后前腿漂移降到 0.02~0.12m。
    legIK?.setLockAllFeet(standing)
    {
      const el = document.getElementById('lv-ik-lock') as HTMLInputElement | null
      if (el) el.checked = ikGroundLock
      const el2 = document.getElementById('lv-ik-footlock') as HTMLInputElement | null
      if (el2) el2.checked = ikFootLock
      const el3 = document.getElementById('lv-ik-lockall') as HTMLInputElement | null
      if (el3) el3.checked = standing
    }
  }
  if (footSwing >= STANDING_FOOT_SWING_DEG && !ikUserOverride) {
    // 诊断：告诉用户为什么这个动作没开钉地
    setStatus(`动作脚踝摆动 ${footSwing.toFixed(0)}°（>${STANDING_FOOT_SWING_DEG}°）→ 自动关闭钉地/锁脚，保留抬脚`)
  }
  hudClip(clip)
  ;($('btn-play') as HTMLButtonElement).textContent = '暂停'
  const m = catalogMotionOf(key)
  $('sel-info').textContent = m
    ? `${key} · ${m.secs}s · ${m.frames}帧 · ${m.loop ? '循环' : '单次'}`
    : key
}

function catalogMotionOf(key: string): CatalogMotion | undefined {
  const [set, idxStr] = key.split('#')
  return catalog?.sets.find((s) => s.set === set)?.motions.find((m) => String(m.idx) === idxStr)
}

// ---------------------------------------------------------------- UI

let catalog: Catalog | null = null
let selectedKey: string | null = null
/** 已载入但被收起的动作套 */
const collapsedSets = new Set<string>()

/** `*_fs` 是面部表情库（每条动作只驱动 5 个通道），不是身体动作 */
function isFaceSet(name: string): boolean {
  return name.toLowerCase().endsWith('_fs')
}

function motionAlias(key: string): string {
  const value = names[key]
  return typeof value === 'string' ? value.trim() : ''
}

function renderList(): void {
  const box = $('motion-list')
  const q = inputEl('search').value.trim().toLowerCase()
  box.replaceChildren()
  const matches = (key: string) =>
    !q || key.toLowerCase().includes(q) || motionAlias(key).toLowerCase().includes(q)
  function appendMotion(key: string, meta = ''): void {
    const alias = motionAlias(key)
    const item = document.createElement('div')
    item.className = 'motion-item' + (key === selectedKey ? ' active' : '')
    item.title = key
    item.innerHTML =
      `<span class="name ${alias ? 'renamed' : ''}">${escapeHtml(alias || key)}</span>` +
      meta + (alias ? '<span class="badge">已命名</span>' : '')
    item.addEventListener('click', () => selectMotion(key))
    box.appendChild(item)
  }

  // 当前预览模型自带的动作：单独一组放最上面，不依赖动作库 catalog
  if (currentModelAnims.length) {
    const MODEL_KEY = '__model__'
    const shown = currentModelAnims.filter(matches)
    const open = !collapsedSets.has(MODEL_KEY) || Boolean(q)
    if (shown.length) {
      const head = document.createElement('div')
      head.className = 'set-head'
      head.innerHTML =
        `<span>${open ? '▾' : '▸'} ${escapeHtml(currentModelLabel)}（模型自带）</span>` +
        `<span>${currentModelAnims.length}</span>`
      head.title = open ? '点击收起' : '点击展开'
      head.addEventListener('click', () => {
        if (collapsedSets.has(MODEL_KEY)) collapsedSets.delete(MODEL_KEY)
        else collapsedSets.add(MODEL_KEY)
        renderList()
      })
      box.appendChild(head)
      if (open) {
        for (const n of shown) appendMotion(n)
      }
    }
  }

  if (!catalog) return
  for (const set of catalog.sets) {
    if (isFaceSet(set.set)) continue
    const items = set.motions.filter((m) => matches(m.key))
    if (q && items.length === 0) continue
    const loaded = loadedSets.has(set)
    // 搜索时强制展开，否则搜到的东西被折叠起来会让人以为没结果
    const open = loaded && (!collapsedSets.has(set.set) || Boolean(q))
    const head = document.createElement('div')
    head.className = 'set-head'
    head.innerHTML =
      `<span>${open ? '▾' : '▸'} ${escapeHtml(set.set)}</span><span>${set.count}</span>`
    head.title = loaded ? (open ? '点击收起' : '点击展开') : '点击载入这套动作'
    head.addEventListener('click', () => {
      void (async () => {
        if (!catalog?.sets.includes(set)) return
        if (!loadedSets.has(set)) {
          head.querySelector('span:last-child')!.textContent = '…'
          await loadSet(set)
          return
        }
        // 已载入 → 折叠 / 展开。
        // 以前这里写的是「播放第一个动作」，于是点表头永远只会切动作、收不起来。
        if (collapsedSets.has(set.set)) collapsedSets.delete(set.set)
        else collapsedSets.add(set.set)
        renderList()
      })()
    })
    box.appendChild(head)
    if (!open) continue
    for (const m of items) {
      appendMotion(m.key, `<span class="meta">${m.secs}s</span>` +
        (m.loop ? '<span class="badge">循环</span>' : ''))
    }
  }
}

function isDuplicateMotion(motion: { dupOf?: number | null }): boolean {
  return typeof motion.dupOf === 'number' && Number.isInteger(motion.dupOf) && motion.dupOf >= 0
}

function escapeHtml(s: string): string {
  return s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!)
}

function selectMotion(key: string): void {
  if (!clips.has(key)) return
  selectedKey = key
  playClip(key)
  const rename = inputEl('rename')
  rename.value = names[key] ?? ''
  rename.disabled = false
  ;(document.getElementById('btn-clear-name') as HTMLButtonElement).disabled = false
  renderList()
}

let libraryDir = ''
let libraryModel = ''
let libraryConfigWrite = Promise.resolve()

async function loadLibrary(dirArg?: string, modelArg?: string): Promise<void> {
  if (serverLocked) return setStatus('请用工坊启动地址重新建立会话')
  const dir = (dirArg ?? libraryDir).trim()
  if (!dir) return setStatus('请先选择动作库（点右上「动作库…」）')
  const selection = beginModelSelection()
  setStatus('加载动作库和模型…')
  let saveWarning = ''
  let model = (modelArg ?? libraryModel).trim()
  try {
    await grantPath(dir, 'read-dir')
    const nextCatalog = await readCatalog(dir).catch(() => null)
    if (!model && nextCatalog?.model) {
      model = /\.glb$/i.test(nextCatalog.model) ? nextCatalog.model : `${nextCatalog.model}.glb`
    }
    if (!model) model = 'em124.glb'
    libraryDir = dir
    libraryModel = model
    const save = libraryConfigWrite.then(async () => {
      if (selection === modelSelection) await writeStudioConfig({ dir, model })
    })
    libraryConfigWrite = save.catch(() => {})
    try {
      await save
    } catch (error) {
      saveWarning = ` · 动作库设置未保存：${error instanceof Error ? error.message : String(error)}`
    }
    if (selection !== modelSelection) return
    const modelDir = dir.replace(/(?:^|[\\/])motions[\\/]?$/i, '')
    const modelPath = libraryPath(modelDir, model)
    await grantPath(modelPath, 'read-file')
    if (selection !== modelSelection) return
    const info = fetchGlbInfo(modelPath)
    const buf = await readGlb(modelDir, model)
    if (selection !== modelSelection) return
    const gltf = await loader.parseAsync(buf, '')
    if (!commitLoadedModel(selection, gltf, model, info, nextCatalog, dir)) return
    if (!nextCatalog) {
      setStatus(`${model} 已载入（自带 ${currentModelAnims.length} 个动作；目录里没有 catalog.json）`)
    }
    void loadNames()
  } catch (error) {
    if (selection === modelSelection) setStatus(`载入失败：${error instanceof Error ? error.message : String(error)}`)
  } finally {
    if (saveWarning && selection === modelSelection) setStatus($('status').textContent + saveWarning)
  }
}

/** 选中的目录可以是 motions（含 catalog.json），也可以是它的上级模型目录。 */
async function openLibraryFolder(folder: string): Promise<void> {
  const dir = folder.trim()
  if (!dir) return
  try {
    await grantPath(dir, 'read-dir')
  } catch (error) {
    setStatus(`载入失败：${error instanceof Error ? error.message : String(error)}`)
    return
  }
  let target = dir
  let cat = await readCatalog(target).catch(() => null)
  if (!cat) {
    const nested = libraryPath(dir, 'motions')
    const granted = await grantPath(nested, 'read-dir').then(() => true).catch(() => false)
    const sub = granted ? await readCatalog(nested).catch(() => null) : null
    if (sub) {
      target = nested
      cat = sub
    }
  }
  if (!cat) {
    setStatus('所选目录没有 catalog.json（请选 motions 目录，或包含 motions 的模型目录）')
    return
  }
  const modelName = cat.model
    ? (/\.glb$/i.test(cat.model) ? cat.model : `${cat.model}.glb`)
    : ''
  await loadLibrary(target, modelName)
}

function bootstrap(): void {
  const viewport = $('viewport')
  initScene(viewport)
  bindIkControls()

  // ---------------- 左侧动作列表折叠 ----------------
  const mainEl = document.querySelector('main') as HTMLElement | null
  let asideCollapsed = false
  let asideBeforeFullscreen: boolean | null = null
  const setAsideCollapsed = (collapsed: boolean): void => {
    asideCollapsed = collapsed
    mainEl?.classList.toggle('aside-collapsed', collapsed)
    window.dispatchEvent(new Event('resize'))
  }
  document.getElementById('btn-aside-collapse')?.addEventListener('click', () => setAsideCollapsed(true))
  document.getElementById('btn-aside-expand')?.addEventListener('click', () => setAsideCollapsed(false))

  // ---------------- 全屏预览 ----------------
  {
    const btn = document.getElementById('btn-fullscreen') as HTMLButtonElement | null
    const root = document.documentElement
    let nativeFullscreen = false
    let wasFullscreen = false
    const isBrowserFullscreen = (): boolean => document.fullscreenElement === root
    const nativeApi = (): { toggle_fullscreen?: () => Promise<{ ok?: boolean; fullscreen?: boolean; error?: string }> } | undefined =>
      (window as unknown as {
        pywebview?: { api?: { toggle_fullscreen?: () => Promise<{ ok?: boolean; fullscreen?: boolean; error?: string }> } }
      }).pywebview?.api
    const syncFullscreenUi = (): void => {
      const on = isBrowserFullscreen() || nativeFullscreen
      if (on !== wasFullscreen) {
        wasFullscreen = on
        if (on) {
          // 进入全屏时默认折叠左侧动作列表，退出时恢复进入前的状态
          asideBeforeFullscreen = asideCollapsed
          setAsideCollapsed(true)
        } else {
          const restore = asideBeforeFullscreen
          asideBeforeFullscreen = null
          setAsideCollapsed(restore === true)
        }
      }
      if (!btn) return
      btn.textContent = on ? '退出全屏' : '全屏预览'
      btn.classList.toggle('on', on)
      btn.title = on ? '退出全屏预览' : '切换全屏预览（Esc 退出全屏）'
    }
    btn?.addEventListener('click', () => {
      void (async () => {
        const api = nativeApi()
        if (typeof api?.toggle_fullscreen === 'function') {
          // 原生窗口（pywebview）：切换应用窗口全屏，比 WebView 内 Fullscreen API 更稳定
          try {
            const r = await api.toggle_fullscreen()
            if (r?.error) {
              setStatus(`全屏切换失败：${r.error}`)
              return
            }
            nativeFullscreen = typeof r?.fullscreen === 'boolean' ? r.fullscreen : !nativeFullscreen
            syncFullscreenUi()
          } catch (e) {
            setStatus(`全屏切换失败：${e instanceof Error ? e.message : String(e)}`)
          }
          return
        }
        if (isBrowserFullscreen()) {
          const req = document.exitFullscreen?.()
          if (req) void req.catch(() => { /* 已退出 */ })
          return
        }
        if (typeof root.requestFullscreen !== 'function') {
          setStatus('当前窗口不支持全屏')
          return
        }
        try {
          await root.requestFullscreen()
        } catch {
          setStatus('当前窗口不支持全屏')
        }
      })()
    })
    document.addEventListener('fullscreenchange', syncFullscreenUi)
    syncFullscreenUi()
  }

  renderer.setAnimationLoop(() => {
    const dt = clock.getDelta()
    hudPerf(dt)
    // 物理诊断：链数 / 最大摆动角 / 强度；顺便标出腿部 IK 的当前模式
    {
      const el = document.getElementById('hud-spring')
      if (el) {
        const n = spring?.count ?? 0
        const sw = spring?.maxSwingDeg ?? 0
        const coll = (spring as unknown as { collisionReport?: number })?.collisionReport ?? 0
        const groundedN = legIK ? legIK.chains.filter((c) => c.grounded).length : 0
        const ikTag = legIK
          ? `腿部 IK ${legIK.chains.length} 链·着地 ${groundedN}/${legIK.chains.length}${ikGroundLock ? '·钉地' : ''}${ikFootLock ? '+锁脚' : ''}`
            + `${legIK.footFix ? '·脚底闭环' : ''}${legIK.rotLimitEnabled ? `·限幅${legIK.footPitchLimit}°` : ''}`
            + `${legIK.lockRotOption !== 'none' ? `·锁轴${legIK.lockRotOption.toUpperCase()}` : ''}`
          : '腿部 IK 关闭'
        // 第二行：每条链的 groundY（学习到的贴地高度）/ rawY（动画原值）/ solvedY（IK 后）
        // P0-1/P0-2 追加：fb=脚底蒙皮最低点、e=脚底误差、corr=闭环累积修正、p/rl=脚踝 pitch/roll。
        // 2026-11-19 用户目视核对脚底贴地时看 fb 即可（目标 ∈ [-0.02,+0.03]）。
        const detail = legIK
          ? legIK.chains.map((c) => `${c.effector.name}: g=${(c.groundY ?? NaN).toFixed(2)} `
            + `r=${c.rawY.toFixed(2)} s=${c.solvedY.toFixed(2)} `
            + `fb=${c.footBottomY === null ? '-' : c.footBottomY.toFixed(3)} `
            + `e=${c.footErr.toFixed(3)} corr=${c.footCorrect.toFixed(2)} `
            + `p=${c.rotPitchDeg.toFixed(0)}° rl=${c.rotRollDeg.toFixed(0)}°`).join(' | ')
          : ''
        const physicsFrozen = currentAction?.paused || mixer?.timeScale === 0
        const springTag = n > 0 && spring
          ? `弹骨 ${spring.physicalCount}/${n} 节 · ${physicsFrozen ? '已冻结 · ' : ''}摆幅 ${sw.toFixed(2)}° · 强度 ${Math.round(spring.strengthValue * 100)}% · 穿插 ${coll} 对`
          : modelRoot ? '当前模型无可用弹骨数据' : '弹骨未载入'
        const finsTag = headFins?.count
          ? ` · 头鳍 ${headFins.count} 片 ${headFins.maxAngleDeg.toFixed(2)}°${studioPhysicsStrength === 0 ? '（关闭）' : ''}`
          : headFins ? ' · 头鳍保持动作姿态' : ''
        el.innerHTML = `${springTag}${finsTag} · ${ikTag}`
          + (detail ? `<br><span style="font-size:11px;opacity:.75">${detail}</span>` : '')
      }
    }
    // 在渲染循环内采集，避免 playClip 从 mixer 的 finished 回调重入 mixer.update。
    motionAudioLoopDelta = 0
    const audioFrame = currentAction?.isRunning() && mixer && mixer.timeScale !== 0
      ? { action: currentAction, token: playClipToken, previousTime: currentAction.time, finished: false }
      : null
    motionAudioFrame = audioFrame
    let springDt = dt
    const startup = springStartup
    if (!currentAction?.paused && mixer?.timeScale !== 0) headFins?.restorePose()
    if (startup && startup.action === currentAction && mixer && !startup.action.paused && mixer.timeScale !== 0) {
      springDt = advanceLegacySpringStartup(mixer, startup, dt, () => {
        if (springStartup === startup) spring?.captureAnimatedStartup()
      })
      if (springStartup === startup && startup.remaining === 0) springStartup = null
    } else {
      mixer?.update(dt)
    }
    motionAudioFrame = null
    // 腿部 IK：链发现/贴地自适应/CCD/脚锁都在 LegIK 里
    // 暂停/冻结帧时不要跑：姿态和目标都不变，而 CCD 不是无状态的（每帧从上一帧
    // 解算后的姿态继续解），会因微小的目标/数值误差反复微调 —— 用户看到的
    // 「暂停时左后足反复抽动」就是这个。暂停时保留上一帧的解算结果即可。
    const frozen = !!currentAction?.paused || (mixer?.timeScale ?? 1) === 0
    if (audioFrame?.finished && audioFrame.action === currentAction && audioFrame.token === playClipToken) {
      motionAudio?.finish(currentAction.getClip().duration, audioFrame.previousTime)
      motionAudioFinishedAction = currentAction
    } else if (!frozen && currentAction?.isRunning()) {
      motionAudioFinishedAction = null
      motionAudio?.setPaused(false)
      motionAudio?.update(currentAction.time, {
        duration: currentAction.getClip().duration,
        loopDelta: motionAudioLoopDelta,
      })
    } else {
      // 自然停在末帧时让一次性声音播完。速度设为零仍暂停声音。
      motionAudio?.setPaused(mixer?.timeScale === 0 || !currentAction || motionAudioFinishedAction !== currentAction)
    }
    if (!frozen) legIK?.update(dt)
    // 物理必须在 mixer 之后：它要读取动画写好的 local quaternion，再让骨骼滞后跟随
    const playingAfterFade = !frozen && currentAction?.isRunning() === true && !!mixer && mixer.time >= headFinsReadyAt
    spring?.update(springDt, frozen || springStartup !== null, playingAfterFade)
    if (playingAfterFade) {
      headFins?.update(dt, studioPhysicsStrength)
    }
    if (currentAction && currentKey) {
      const { duration } = currentAction.getClip()
      $('progress').textContent = `${currentAction.time.toFixed(1)}s / ${duration.toFixed(1)}s · 音效 ${motionAudio?.activeVoiceCount ?? 0}`
    }
    updateRoamCamera(dt)
    if (!roamEnabled) controls.update()
    try {
      renderer.render(scene, camera)
    } catch (err) {
      const w = window as unknown as { __rerr?: boolean }
      if (!w.__rerr) {
        w.__rerr = true
        console.log('[studio] RENDER ERROR', err instanceof Error ? err.stack : String(err))
      }
    }
    frames++
    if (frames === 5 || frames === 30) {
      const meshes: THREE.Object3D[] = []
      modelRoot?.traverse((o) => { const m = o as THREE.Mesh; if (m.isMesh) meshes.push(m) })
      const info = meshes.map((m) => {
        const mesh = m as THREE.SkinnedMesh
        mesh.geometry.computeBoundingSphere()
        const bs = mesh.geometry.boundingSphere!
        return `${mesh.type}@${(mesh.matrixWorld.elements[12]).toFixed(1)},${(mesh.matrixWorld.elements[13]).toFixed(1)},${(mesh.matrixWorld.elements[14]).toFixed(1)} bsR=${bs.radius.toFixed(2)} bsC=${bs.center.toArray().map((v) => +v.toFixed(1))} visible=${mesh.visible} skinned=${!!(mesh as THREE.SkinnedMesh).isSkinnedMesh}`
      })
      console.log(`[studio] f${frames} dc=${renderer.info.render.calls} tris=${renderer.info.render.triangles} cam=${JSON.stringify(camera.position.toArray().map((v) => +v.toFixed(2)))}`)
      if (modelRoot) {
        const wb = new THREE.Box3().setFromObject(modelRoot)
        const root = modelRoot.children[0]
        console.log('[studio] worldbox',
          JSON.stringify(wb.isEmpty() ? null : wb.min.toArray().map((v) => +v.toFixed(1))),
          JSON.stringify(wb.isEmpty() ? null : wb.max.toArray().map((v) => +v.toFixed(1))),
          'rootPos=', root ? JSON.stringify((root as THREE.Bone).position.toArray().map((v) => +v.toFixed(2))) : '-')
      }
      info.forEach((l) => console.log('[studio] mesh', l))
    }
  })

  void (async () => {
    const initialSelection = modelSelection
    await probeServer()
    if (initialSelection !== modelSelection) return
    if (serverLocked) {
      setStatus('工坊会话未建立，请重新打开工坊启动地址')
      return
    }
    await loadNames()
    if (initialSelection !== modelSelection) return
    setStatus(
      serverOk
        ? '就绪（命名会写进 motion-names.json）'
        : '独立模式：没连上本地服务，命名只存浏览器 localStorage',
    )
    if (serverOk) {
      // 先载入已保存目录，再自动检测游戏目录 + 填默认解包目录（不覆盖用户已填/已保存的值）。
      await Promise.all([loadPaths(), loadGenPaths(true)])
      if (initialSelection !== modelSelection) return
      void autoFillGenPaths()
    }
    const cfg = await readStudioConfig()
    if (initialSelection !== modelSelection) return
    loadRoamKeys(cfg?.[ROAM_CONFIG_FIELD])
    loadRoamSettings(cfg?.[ROAM_SETTINGS_FIELD])
    loadAutoUpdateSetting(cfg?.[AUTO_UPDATE_FIELD])
    checkUpdatesOnStartup()
    if (typeof cfg?.dir === 'string' && cfg.dir) libraryDir = cfg.dir
    if (typeof cfg?.model === 'string' && cfg.model) libraryModel = cfg.model
    if (!libraryDir) libraryDir = '测试用模型/em124/motions'
    if (!libraryModel) libraryModel = 'em124.glb'
    // ?glb=<绝对路径>&clip=<动作名>&t=<秒>：直接预览指定 GLB，
    // 并可冻结在某个动作的某一帧 —— 截图对比（IK 开/关）靠它取同一帧。
    // 不走 loadLibrary，所以不会改动已保存的动作库目录配置。
    const q = new URLSearchParams(location.search)
    const glbQ = q.get('glb')
    if (glbQ) {
      const result = await previewGlb(glbQ)
      if (result.status !== 'committed' || result.selection !== modelSelection) return
      const clipQ = q.get('clip')
      if (clipQ && clips.has(clipQ)) {
        const tQ = q.has('t') ? Number(q.get('t')) : NaN
        // 指定停帧时，默认动作的淡出也会被冻结，须先清除其混合权重。
        if (Number.isFinite(tQ)) mixer?.stopAllAction()
        playClip(clipQ)
        if (Number.isFinite(tQ) && currentAction && mixer) {
          // 冻结帧：停 mixer 时间而不是 action.paused（后者会让动画停写属性）
          const dur = currentAction.getClip().duration || tQ
          mixer.timeScale = 0
          currentAction.stopFading()
          currentAction.setEffectiveWeight(1)
          currentAction.paused = false
          currentAction.time = Math.min(Math.max(tQ, 0), dur)
          mixer.update(0)
          motionAudio?.seek(currentAction.time)
        }
      }
    } else if (q.has('auto')) {
      void loadLibrary()
    }
  })()

  $('search').addEventListener('input', renderList)

  // 浏览输入框为空时回填上次用过的目录（和选择器共用同一份记忆）

  // ------------------------------------------------------------ 模型转换面板
  let lastConvert: { name?: string; out?: string; motionDir?: string } = {}
  let detectedModel: { dir: string; name: string } | undefined
  let manualOutputName = ''

  // ---- 怪物转换弹窗共用：路径拼接 / 默认名 / 模型输出目录 ----
  let modelOutRoot = ''
  function joinPath(base: string, ...parts: string[]): string {
    const sep = base.includes('\\') ? '\\' : '/'
    let out = base.replace(/[\\/]+$/, '')
    for (const part of parts) {
      out += sep + String(part).replace(/^[\\/]+|[\\/]+$/g, '')
    }
    return out
  }
  function defaultMonsterName(em: string, variant: string): string {
    const e = String(em || '').trim().toLowerCase()
    const v = String(variant || '').trim()
    if (!e) return ''
    if (e.startsWith('ec')) return `${e}_${v || '00'}`
    return v && v !== '00' ? `${e}_${v}` : e
  }
  async function ensureModelRoot(): Promise<string> {
    if (modelOutRoot) return modelOutRoot
    try {
      const r = await studioJson('api/glb-models', { cache: 'no-store' })
      modelOutRoot = String(r.modelRoot || '') || (r.root ? joinPath(String(r.root), '模型') : '')
    } catch { /* 保持空，后面会提示 */ }
    return modelOutRoot
  }
  inputEl('cv-out').addEventListener('input', () => {
    const name = inputEl('cv-out').value.trim().split(/[\\/]/).pop() ?? ''
    manualOutputName = /\.glb$/i.test(name) ? name : ''
  })

  async function detectModelFolder(dir: string): Promise<{
    ok: boolean; name: string; defaultOut: string; mrl3: number; tex: number; texPng: number; reason?: string
  }> {
    const res = await studioRequest(`api/detect?dir=${encodeURIComponent(dir)}`, { cache: 'no-store' })
    if (!res.ok) throw new Error(`模型检测失败：HTTP ${res.status}`)
    return res.json()
  }
  /** 最近一次转换产物的绝对路径（「预览模型」的默认目标） */
  let previewPath = ''

  // ---- 模型预检：先读 mrl3 / lmt，再决定怎么转 ----
  interface InspectSlot { base: string; png: boolean; tex: boolean }
  interface InspectMat {
    name: string
    albedo?: string
    slots: Record<string, InspectSlot>
    /** mrl3 里材质头写的整体不透明度（1 = 不透明） */
    alpha?: number
    /** 着色器类型，如 CBMhMaterialEMLocal */
    shader?: string
    alphaFlag?: [number, number]
    /** 游戏自己的渲染参数（mrl3 属性块），转换时自动按它决定 alpha / 金属度 */
    game?: {
      translucency: number
      refraction: number
      alphaTest: number
      metallic: number
      roughness: number
      suspect: boolean
    }
  }
  interface InspectLmt {
    path: string; set: string; file: string; face: boolean
    entries: number; live: number; error?: string | null
  }
  interface InspectInfo {
    ok: boolean; name: string; mod3: string; dir: string
    bones: number; parts: number; materials: InspectMat[]
    textures: { png: number; texOnly: number; missing: number }
    lmts: InspectLmt[]; defaultLmt?: string; spring?: string | null
  }
  interface MotionItem {
    index: number
    frames: number
    secs: number
    loop: boolean
    paths: number
    hash?: string
    /** 内容与哪个序号完全相同；null/undefined = 该组第一个 */
    dupOf?: number | null
    /** 「全部动作库」模式下该条动作来自哪个 lmt */
    lmt?: string
  }

  let conversionInspection = 0
  let motionListRequest = 0
  const cv = {
    cur: null as InspectInfo | null,
    motions: [] as MotionItem[],
    lmt: '',
    showDups: false,
    picked: new Set<number>(),
    detectEl: () => $('cv-detect'),
    logEl: () => $('cv-log'),
    setLog(text: string): void {
      const el = cv.logEl()
      el.textContent = text
      el.hidden = !text
      el.scrollTop = el.scrollHeight
    },
    setDetect(ok: boolean, text: string): void {
      const el = cv.detectEl()
      el.textContent = text
      el.className = 'hint' + (ok ? ' ok' : ' err')
    },
    async detect(): Promise<void> {
      const request = ++conversionInspection
      ++motionListRequest
      const dir = inputEl('cv-dir').value.trim()
      cv.cur = null
      cv.lmt = ''
      cv.motions = []
      cv.picked.clear()
      $('cv-mot-list').replaceChildren()
      $('cv-mot-count').textContent = ''
      $('btn-cv-dups').hidden = true
      cv.updatePicked()
      if (!dir) return cv.setDetect(false, '请先填原模型文件夹')
      const current = () => request === conversionInspection && inputEl('cv-dir').value.trim() === dir
      cv.setDetect(true, '检测中…')
      try {
        await grantPath(dir, 'read-dir')
        if (!current()) return
        const r = await detectModelFolder(dir)
        if (!current()) return
        if (r.ok) {
          detectedModel = { dir, name: r.name }
          cv.setDetect(true, `找到 ${r.name}（mrl3 ${r.mrl3} / tex ${r.tex} / png ${r.texPng}）`)
          if (!inputEl('cv-out').value) inputEl('cv-out').value = r.defaultOut
          lastConvert = { ...lastConvert, name: r.name }
          void cv.inspect(dir, current)
          return
        }
        cv.setDetect(false, r.reason || '检测失败')
      } catch (e) {
        if (current()) cv.setDetect(false, `检测失败：${e}`)
      }
    },
    /** 直接把**原模型**按预览配置转成临时 GLB 并加载，不用先正式转换。
     *
     *  以前只能预览「已经转换出来的 glb」，等于要把参数赌一遍才知道对不对。
     *  代价：convert.py 里光解析 .mod3 就要 18 秒（纯 Python 逐条 unpack），
     *  加贴图与几何首次约 5~10 秒（mod3 已改 numpy 批量解析、贴图走快速编码）；
     *  结果按「模型 + 参数」哈希缓存，同参数再点秒开。
     */
    async previewSource(): Promise<void> {
      const dir = inputEl('cv-dir').value.trim()
      if (!dir) {
        cv.setDetect(false, '请先填原模型文件夹')
        return
      }
      const btn = $('btn-cv-preview-src') as HTMLButtonElement
      if (btn.disabled) return
      btn.disabled = true
      const selection = beginModelSelection()
      const t0 = performance.now()
      setStatus('正在解析原模型…（首次几秒，同参数第二次秒开）')
      // 没勾任何动作时兜底用第一个（不重复的）动作：预览的意义就是看动作对不对，
      // 空着进去只会看到一具站着的模型，还得再点一次
      let specs = cv.pickedSpecs()
      if (!specs.length && cv.lmt && cv.motions.length && detectedModel?.dir === dir) {
        const m = cv.motions.find((x) => !isDuplicateMotion(x)) ?? cv.motions[0]
        const lmtPath = m.lmt || cv.lmt
        const set = lmtPath.split(/[\\/]/).slice(-2, -1)[0] || 'anim'
        specs = [`${set}#${m.index}:${m.index}@${lmtPath}`]
        setStatus(`未勾选动作，预览用 #${m.index}`)
      }
      try {
        await grantPath(dir, 'read-dir')
        const r = (await studioJson('api/preview', {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({
            dir,
            texSize: Number(inputEl('cv-preview-size').value),
            materialExt: (inputEl('cv-ext') as HTMLInputElement).checked,
            blendStrength: Number(inputEl('cv-blend').value),
            // 预览固定不平滑：平滑交给右下角的实时面板（默认取转换面板的 σ），
            // 这样拖滑块能立刻看到差别，而不是「转的时候已经糊过一次」
            animSmoothMs: 0,
            animSpecs: specs,
          }),
        })) as {
          ok: boolean; path?: string; cached?: boolean; secs?: number
          error?: string; log?: string
        }
        if (selection !== modelSelection) return
        if (!r?.ok || !r.path) {
          cv.setDetect(false, `预览失败：${r?.error ?? '未知错误'}`)
          if (r?.log) cv.setLog(r.log)
          return
        }
        setStatus(r.cached ? '预览缓存命中，加载…' : `预览已生成（${r.secs}s），加载…`)
        const result = await previewGlb(r.path, false, selection)
        if (result.status !== 'committed' || selection !== modelSelection) return
        setStatus(specs.length === 0
          ? '预览就绪（未选动作库 → 不含动画；先点「检测」并勾动作）'
          : `原模型预览就绪${r.cached ? '（缓存）' : `（${r.secs}s）`} —— 右下角可直接调材质`)
      } catch (e) {
        if (selection === modelSelection) cv.setDetect(false, `预览失败：${e instanceof Error ? e.message : String(e)}`)
      } finally {
        btn.disabled = false
        console.log('[studio] preview source', ((performance.now() - t0) / 1000).toFixed(1), 's')
      }
    },
    /** 读模型详情（骨骼 / 材质 / 贴图状态 / 动作库），只读不转换 */
    async inspect(dir: string, current: () => boolean): Promise<void> {
      $('cv-model').hidden = false
      $('cv-model-sum').textContent = '正在读取模型（mrl3 / 动画库）…'
      $('cv-mot-list').innerHTML = ''
      $('btn-cv-dups').hidden = true
      try {
        const r = (await studioJson('api/inspect', {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ dir }),
        })) as InspectInfo & { error?: string }
        if (!current()) return
        if (!r?.ok) {
          $('cv-model-sum').textContent = `读取失败：${r?.error ?? '未知错误'}`
          return
        }
        cv.cur = r
        cv.renderModel(r)
        const first = r.defaultLmt
          || r.lmts.find((l) => !l.face && l.live > 0)?.path
          || ''
        await cv.loadMotions(first)
      } catch (e) {
        if (current()) $('cv-model-sum').textContent = `读取失败：${e}`
      }
    },

    renderModel(info: InspectInfo): void {
      const t = info.textures
      const lines = [
        `<b>${info.name}</b> · ${info.bones} 骨骼 · ${info.parts} 部件 · ${info.materials.length} 材质`,
        `贴图：png <b>${t.png}</b> / 仅 .tex ${t.texOnly} / 缺失 ${t.missing}`,
      ]
      if (t.texOnly > 0) {
        lines.push(`<span class="warn">有 ${t.texOnly} 张贴图只有 .tex，转换时会自动解码成 png`
          + `（首次稍慢，之后走缓存）。</span>`)
      }
      if (!info.spring) lines.push('<span class="warn">没有 .spn2，转换后没有弹骨（尾巴不会甩）。</span>')
      $('cv-model-sum').innerHTML = lines.join('<br>')

      // 材质 × 贴图槽状态
      const rows = info.materials.map((m) => {
        const slots = Object.entries(m.slots).map(([k, v]) => {
          const cls = v.png ? '' : v.tex ? 'texonly' : 'miss'
          const mark = v.png ? '✓' : v.tex ? '.tex' : '缺'
          return `<span class="${cls}">${k}:${mark}</span>`
        }).join(' ')
        // 材质头里的 alpha 系数 / 着色器类型。
        // 注意：MHW 里 0.5 是绝大多数材质的「默认值」，不代表真的半透明
        // （实际是否透明由 shader 与贴图 alpha 决定）。只有明显偏低的才标出来，
        // 否则每条都写 50% 反而会误导。
        const meta: string[] = []
        if (typeof m.alpha === 'number' && m.alpha < 0.2) {
          meta.push(`<span class="warn">材质 alpha ${(m.alpha * 100).toFixed(1)}%</span>`)
        }
        if (m.shader) {
          meta.push(`<span class="dim">${m.shader.replace(/^CBMh?Material/, '')}</span>`)
        }
        // 游戏参数：半透明度 / 折射 / alpha test 阈值。转换器就是按这些自动
        // 决定 alphaMode 的，放在这里方便核对"为什么这块冰被当成遮罩"。
        if (m.game && !m.game.suspect) {
          const g = m.game
          const bits = [`T${g.translucency.toFixed(2)}`]
          if (g.refraction > 0) bits.push(`R${g.refraction.toFixed(2)}`)
          if (g.alphaTest > 0) bits.push(`AT${g.alphaTest.toFixed(2)}`)
          meta.push(`<span class="dim">${bits.join(' ')}</span>`)
          // 与 convert.py 的 material_extensions() 同一条判据：这两道门都过，
          // 转换时才会写 KHR_materials_transmission —— 在这里标出来，
          // 免得「为什么这块是玻璃」又要去翻日志。
          if (g.translucency > 0.2 && g.refraction > 0.15) {
            meta.push(`<span class="warn">透射 ${g.refraction.toFixed(2)}</span>`)
          }
        } else if (m.game?.suspect) {
          meta.push('<span class="dim">参数校验失败</span>')
        }
        const tail = meta.length ? ` ${meta.join(' ')}` : ''
        return `<div class="row"><span class="mname">${m.name}</span> ${slots}${tail}</div>`
      })
      $('cv-mats').innerHTML = rows.join('') || '(没有材质)'

      const sel = $('cv-lmt') as HTMLSelectElement
      sel.innerHTML = ''
      const live = info.lmts.filter((l) => !l.face && l.live > 0)
      if (live.length) {
        const all = document.createElement('option')
        all.value = '*'
        all.textContent = `全部动作库（${live.length} 个 lmt · ${live.reduce((n, l) => n + l.live, 0)} 个动作）`
        sel.appendChild(all)
      }
      for (const l of info.lmts) {
        if (l.face || !l.live) continue
        const o = document.createElement('option')
        o.value = l.path
        o.textContent = `${l.set}（${l.live} 个动作）`
        if (l.path === info.defaultLmt) o.selected = true
        sel.appendChild(o)
      }
      if (!sel.options.length) {
        const o = document.createElement('option')
        o.value = ''
        o.textContent = '（没有可用的动作库）'
        sel.appendChild(o)
      }
    },

    async loadMotions(lmt: string): Promise<void> {
      const request = ++motionListRequest
      const source = cv.cur
      const dir = inputEl('cv-dir').value.trim()
      const current = () => request === motionListRequest && source === cv.cur && inputEl('cv-dir').value.trim() === dir
      cv.lmt = ''
      cv.motions = []
      cv.picked.clear()
      $('cv-mot-list').replaceChildren()
      $('btn-cv-dups').hidden = true
      cv.updatePicked()
      if (!lmt || !source) {
        $('cv-mot-list').innerHTML = ''
        $('cv-mot-count').textContent = ''
        return
      }
      $('cv-mot-count').textContent = '读取动作…'
      try {
        let motions: MotionItem[] = []
        if (lmt === '*') {
          const mod3 = source.mod3
          if (!mod3) {
            $('cv-mot-count').textContent = '读取失败：缺少 mod3 路径'
            return
          }
          await grantPath(mod3, 'read-file')
          if (!current()) return
          const scan = (await studioJson('api/scan-actions', {
            method: 'POST',
            headers: { 'content-type': 'application/json' },
            body: JSON.stringify({ gen: 'mhw', mod3 }),
          })) as {
            ok: boolean; error?: string
            groups?: Array<{ path: string; label: string; clips: Array<Record<string, unknown>> }>
          }
          if (!current()) return
          if (!scan?.ok) {
            $('cv-mot-count').textContent = `读取失败：${scan?.error ?? ''}`
            return
          }
          for (const group of scan.groups || []) {
            for (const clip of group.clips || []) {
              motions.push({
                index: Number(clip.index),
                frames: 0,
                secs: Number(clip.seconds || 0),
                loop: Boolean(clip.loop),
                paths: Number(clip.paths || 0),
                dupOf: (clip.dupOf as number | null | undefined) ?? null,
                lmt: group.path,
              })
            }
          }
        } else {
          await grantPath(lmt, 'read-file')
          if (!current()) return
          const r = (await studioJson('api/motions', {
            method: 'POST',
            headers: { 'content-type': 'application/json' },
            body: JSON.stringify({ mod3: source.mod3, lmt }),
          })) as { ok: boolean; motions?: MotionItem[]; error?: string }
          if (!current()) return
          if (!r?.ok) {
            $('cv-mot-count').textContent = `读取失败：${r?.error ?? ''}`
            return
          }
          motions = r.motions ?? []
        }
        cv.motions = motions
        cv.lmt = lmt
        // 默认勾选**全部**不重复动作（含动作文件夹里所有 lmt），不再只勾前三个
        const unique = cv.motions
          .map((m, i) => (isDuplicateMotion(m) ? -1 : i))
          .filter((i) => i >= 0)
        cv.picked = new Set(unique)
        cv.renderMotions()
      } catch (e) {
        if (current()) $('cv-mot-count').textContent = `读取失败：${e}`
      }
    },

    renderMotions(): void {
      const list = $('cv-mot-list')
      list.innerHTML = ''
      // 已经勾选的重复项在折叠后继续显示。
      const rows = cv.motions
        .map((m, i) => ({ m, i }))
        .filter(({ m, i }) => cv.showDups || !isDuplicateMotion(m) || cv.picked.has(i))
      for (const { m, i } of rows) {
        const label = document.createElement('label')
        const cb = document.createElement('input')
        cb.type = 'checkbox'
        cb.dataset.i = String(i)
        cb.checked = cv.picked.has(i)
        const idx = document.createElement('span')
        idx.className = 'idx'
        idx.textContent = `#${m.index}`
        const meta = document.createElement('span')
        meta.textContent =
          `${m.secs.toFixed(2)}s · ${m.paths}通道${m.loop ? ' · 循环' : ''}` +
          (isDuplicateMotion(m) ? ` · = #${m.dupOf}` : '')
        label.append(cb, idx, meta)
        if (isDuplicateMotion(m)) label.classList.add('dup')
        cb.addEventListener('change', () => {
          if (cb.checked) cv.picked.add(i)
          else cv.picked.delete(i)
          label.classList.toggle('on', cb.checked)
          cv.updatePicked()
        })
        label.classList.toggle('on', cb.checked)
        list.appendChild(label)
      }
      const uniq = cv.motions.filter((m) => !isDuplicateMotion(m)).length
      const btn = $('btn-cv-dups')
      btn.textContent = cv.showDups
        ? `折叠重复 (${cv.motions.length - uniq})`
        : `显示重复 (${cv.motions.length - uniq})`
      btn.classList.toggle('on', cv.showDups)
      btn.hidden = cv.motions.length <= uniq   // 没有重复就不显示这个开关
      $('cv-mot-count').textContent =
        cv.motions.length === uniq
          ? `共 ${cv.motions.length} 个动作`
          : `共 ${cv.motions.length} 个动作 · ${uniq} 个不同`
      cv.updatePicked()
    },

    /** 勾选的动作 → convert.py 的 --anim 参数（NAME:INDEX@LMT） */
    pickedSpecs(): string[] {
      if (!cv.lmt || detectedModel?.dir !== inputEl('cv-dir').value.trim()) return []
      const out: string[] = []
      for (const i of Array.from(cv.picked).sort((a, b) => a - b)) {
        const m = cv.motions[i]
        if (!m) continue
        const lmtPath = m.lmt || cv.lmt
        const set = lmtPath.split(/[\\/]/).slice(-2, -1)[0] || 'anim'
        out.push(`${set}#${m.index}:${m.index}@${lmtPath}`)
      }
      return out
    },

    updatePicked(): void {
      const n = cv.pickedSpecs().length
      $('cv-picked').textContent = n ? `已选 ${n} 个` : '未选（只转几何）'
    },

    setAllPicked(on: boolean): void {
      // 全选只作用于**当前显示**的条目，避免把被折叠的重复项也一起勾上
      const visible: number[] = []
      $('cv-mot-list').querySelectorAll('input[type=checkbox]').forEach((el) => {
        const cb = el as HTMLInputElement
        const i = Number(cb.dataset.i)
        cb.checked = on
        cb.parentElement?.classList.toggle('on', on)
        if (on) visible.push(i)
      })
      if (on) for (const i of visible) cv.picked.add(i)
      else cv.picked.clear()
      cv.updatePicked()
    },

    toggleDups(): void {
      cv.showDups = !cv.showDups
      cv.renderMotions()
    },

    async browse(): Promise<void> {
      // 1) 原生窗口（pywebview）有系统目录对话框，优先用它
      const r = await pickNativeFolder()
      if (r === '') return
      if (r !== null) {
        inputEl('cv-dir').value = r
        setLastDir('cv-dir', r)
        await cv.detect()
        return
      }
      // 2) 浏览器形态没有原生对话框 → 用本地服务的目录浏览
      if (!serverOk) {
        cv.setDetect(false, '目录浏览需要本地服务（python tools/motion_studio.py）')
        return
      }
      await bmOpen(inputEl('cv-dir').value.trim())
    },
  }

  /** 导出参数：**有模型在预览时就以实时面板为准**（这就是「预览调到满意再导出」），
   *  没有模型（还没预览）才回落到转换面板上的值。 */
  const cvOpts = (): Record<string, number | string | boolean | undefined> => {
    const lv = matSnaps.length ? liveValues() : null
    return {
      texSize: Number(inputEl('cv-tex').value),
      normalSize: Number(inputEl('cv-normal').value),
      rmtSize: Number(inputEl('cv-rmt').value),
      blendStrength: lv ? lv.blend : Number(inputEl('cv-blend').value),
      shellMinAlpha: Number(inputEl('cv-smin').value),
      // 高斯低通 σ（毫秒）。0 = 关掉。以前这一步靠外挂脚本，
      // 现在转换时直接做进烘焙，导出的模型不用再二次处理。
      animSmoothMs: lv ? lv.smoothMs : Number(inputEl('cv-smooth').value),
      // 实时面板的材质参数（倍率语义，1 = 保持 mrl3 的值）
      normalStrength: lv ? lv.normal : undefined,
      metalScale: lv ? lv.metalScale : undefined,
      roughScale: lv ? lv.roughScale : undefined,
      transmissionScale: lv ? lv.transmissionScale : undefined,
      doubleSided: lv ? lv.doubleSided : undefined,
      // KHR_materials_transmission / ior：按 mrl3 的 fRefraction 自动写
      materialExt: (inputEl('cv-ext') as HTMLInputElement).checked,
      // 缩放通道（usage=2）：默认保留（呼吸 / 挤压拉伸），取消勾选才丢
      scaleDamp: (inputEl('cv-scale') as HTMLInputElement).checked ? 1 : 0,
      // 曲线采样方式：baked = 逐帧采样到等距时间点 + LINEAR（Blender 导出 glTF
      // 的做法）；cubic = 保留原始稀疏关键帧 + CUBICSPLINE。
      interp: inputEl('cv-interp').value,
    }
  }

  // 滑块数值回显。三个「长边上限」滑块 0 = 保持原尺寸，直接显示 0 会让人
  // 以为是 bug，这里换成文字。
  const SIZE_SLIDERS = new Set(['cv-tex', 'cv-normal', 'cv-rmt'])
  const showSliderValue = (id: string): void => {
    const v = inputEl(id).value
    const isSize = SIZE_SLIDERS.has(id)
    if (isSize && Number(v) <= 0) $(`${id}-v`).textContent = '原尺寸'
    else if (id === 'cv-smooth') $(`${id}-v`).textContent = Number(v) <= 0 ? '关' : `${v}ms`
    else $(`${id}-v`).textContent = v
  }
  for (const id of ['cv-tex', 'cv-normal', 'cv-rmt', 'cv-blend', 'cv-smin', 'cv-smooth']) {
    inputEl(id).addEventListener('input', () => showSliderValue(id))
    showSliderValue(id)
  }

  // 代际选项卡（MHW / MHR / MHWS）的逻辑在下面「路径设置」一节统一绑定。
  $('btn-cv-preview').addEventListener('click', () => {
    const explicit = inputEl('cv-out').value.trim()
    const target = explicit || previewPath
    if (!target) {
      cv.setDetect(false, '先转换一次，或填「输出 GLB」路径')
      return
    }
    void previewGlb(target, Boolean(explicit))
  })

  // ---- MHW「源模型」：从已解包文件（.mod3）里选 ----
  const cvMod3Pick = document.getElementById('cv-mod3-pick') as HTMLSelectElement | null
  async function refreshMod3List(): Promise<void> {
    if (!cvMod3Pick) return
    const extract = (document.getElementById('mhw-extract') as HTMLInputElement | null)?.value.trim() || ''
    if (!extract) {
      cvMod3Pick.innerHTML = '<option value="">（先填 MHW 解包目录）</option>'
      return
    }
    try {
      await grantPath(extract, 'read-dir')
      const r = await studioJson(`api/unpack-mod3?dir=${encodeURIComponent(extract)}`,
        { cache: 'no-store' }) as Record<string, unknown>
      const keep = cvMod3Pick.value
      cvMod3Pick.innerHTML = ''
      const ph = document.createElement('option')
      ph.value = ''
      const count = Number(r.count || 0)
      ph.textContent = r.ok === false
        ? `（${String(r.error || '读取失败')}）`
        : (count ? `（已解包 ${count} 个 .mod3，选一个）` : '（解包目录里还没有 .mod3）')
      cvMod3Pick.appendChild(ph)
      for (const f of (r.files as Array<Record<string, unknown>>) || []) {
        const o = document.createElement('option')
        o.value = String(f.path || '')
        o.textContent = String(f.rel || f.name || '')
        cvMod3Pick.appendChild(o)
      }
      if (keep) cvMod3Pick.value = keep
    } catch (e) {
      cvMod3Pick.innerHTML = `<option value="">（读取失败：${e}）</option>`
    }
  }
  cvMod3Pick?.addEventListener('change', () => {
    const picked = cvMod3Pick.value
    if (!picked) return
    const dir = picked.replace(/[\\/][^\\/]*$/, '')
    inputEl('cv-dir').value = dir
    setLastDir('cv-dir', dir)
    void cv.detect()
  })
  cvMod3Pick?.addEventListener('focus', () => { void refreshMod3List() })
  document.getElementById('btn-cv-mod3-refresh')?.addEventListener('click', () => void refreshMod3List())

  // ---- 目录/文件选择器（浏览器形态下代替原生对话框）----
  /** cv-dir = 选原模型文件夹；cv-out = 选输出目录；model = 打开已有 GLB 预览；library = 选动作库目录 */
  let bmDir = ''
  let bmMode: BrowseMode = 'cv-dir'

  const { getLastDir, setLastDir } = createFolderHistory(setStatus)

  const bmPath = (): HTMLInputElement => $('bm-path') as HTMLInputElement

  async function bmOpen(start: string, mode: BrowseMode = 'cv-dir'): Promise<void> {
    bmMode = mode
    const modal = $('browse-modal')
    modal.hidden = false
    $('bm-title').textContent =
      mode === 'model' ? '打开已有模型'
        : mode === 'cv-out' ? '选择输出目录'
          : mode === 'library' ? '选择动作库目录（含 catalog.json 的 motions，或其上级）'
            : '选择原模型文件夹'
    // 文件模式下点文件就直接预览，「用这个目录」没有意义
    $('bm-pick').hidden = mode === 'model'
    $('bm-newdir').hidden = mode === 'model' || mode === 'library'
    // 打开模型固定默认到 MH-studio/GLB；其他选择器仍回落到上次用过的目录。
    const fallback = mode === 'model' ? await ensureModelRoot() : await getLastDir(mode)
    await bmLoad(start || fallback)
  }

  // 页面加载时回填上次目录（getLastDir 需要 serverOk / abs，放到这里才可用）
  void (async () => {
    const pairs: [string, BrowseMode][] = [
      ['cv-dir', 'cv-dir'],
      ['cv-out', 'cv-out'],
    ]
    for (const [id, mode] of pairs) {
      const el = inputEl(id)
      if (!el || el.value) continue
      const v = await getLastDir(mode)
      if (v) el.value = v
    }
  })()

  /** 盘符 + 常用位置：以前只能一路点「上级」，到盘符根就出不去了 */
  function bmFillJump(roots?: { name: string; path: string }[],
                      places?: { name: string; path: string }[]): void {
    const sel = $('bm-jump') as HTMLSelectElement
    const keep = sel.value
    sel.replaceChildren()
    const ph = document.createElement('option')
    ph.value = ''
    ph.textContent = '跳转到…'
    sel.appendChild(ph)
    for (const r of roots || []) {
      const o = document.createElement('option')
      o.value = r.path
      o.textContent = `💾 ${r.name}`
      sel.appendChild(o)
    }
    for (const p of places || []) {
      const o = document.createElement('option')
      o.value = p.path
      o.textContent = p.name
      sel.appendChild(o)
    }
    sel.value = ''
    void keep
  }

  async function bmLoad(dir: string): Promise<void> {
    try {
      const ext = bmMode === 'model' ? '&ext=.glb,.gltf' : ''
      const res = await studioRequest(`api/browse?dir=${encodeURIComponent(dir)}${ext}`, {
        cache: 'no-store',
      })
      const r = (await res.json()) as {
        ok?: boolean
        dir?: string
        parent?: string
        dirs?: { name: string; path: string }[]
        files?: { name: string; path: string; size: number }[]
        roots?: { name: string; path: string }[]
        places?: { name: string; path: string }[]
        reason?: string
      }
      bmFillJump(r.roots, r.places)
      if (!r.ok) {
        // 目录不存在时仍把用户输入的路径留在框里，方便他改一个字符重试
        if (!bmPath().value) bmPath().value = dir
        setStatus(r.reason || '读取目录失败')
        return
      }
      bmDir = r.dir || ''
      bmPath().value = bmDir
      // 记住这次浏览到的目录（下次打开选择器直接从这里开始）；打开模型固定
      // 回 MH-studio/GLB，不再沿用旧模型目录/用户目录的记忆。
      if (bmMode !== 'library' && bmMode !== 'model') setLastDir(bmMode, bmDir)
      const up = $('bm-up') as HTMLButtonElement
      up.dataset.parent = r.parent || ''
      up.disabled = !r.parent
      const box = $('bm-list')
      box.replaceChildren()
      for (const d of r.dirs || []) {
        const el = document.createElement('div')
        el.className = 'bm-item'
        el.innerHTML = '<span class="ic">▸</span><span></span>'
        el.lastElementChild!.textContent = d.name
        el.title = d.path
        el.addEventListener('click', () => void bmLoad(d.path))
        box.appendChild(el)
      }
      for (const f of bmMode === 'library' ? [] : (r.files || [])) {
        const el = document.createElement('div')
        el.className = 'bm-item bm-file'
        el.innerHTML = '<span class="ic">◈</span><span></span><span class="sz"></span>'
        el.children[1].textContent = f.name
        el.querySelector('.sz')!.textContent = `${(f.size / 1048576).toFixed(1)} MB`
        el.title = f.path
        el.addEventListener('click', () => {
          $('browse-modal').hidden = true
          void previewGlb(f.path, true)
        })
        box.appendChild(el)
      }
      if (!(r.dirs || []).length && (bmMode === 'library' || !(r.files || []).length)) {
        const el = document.createElement('div')
        el.className = 'bm-empty'
        el.textContent = bmMode === 'model'
          ? '（这个目录里没有 .glb / .gltf）'
          : bmMode === 'library'
            ? '（没有子目录；如当前目录就是动作库，请点「用这个目录」）'
            : '（没有子目录）'
        box.appendChild(el)
      }
    } catch (e) {
      setStatus(`读取失败：${e instanceof Error ? e.message : String(e)}`)
    }
  }

  /** 在当前目录下新建文件夹：列表顶部插一行输入，回车即建并进入 */
  function bmNewDir(): void {
    if (!bmDir) return
    const box = $('bm-list')
    const row = document.createElement('div')
    row.className = 'bm-item'
    row.innerHTML = '<span class="ic">＋</span><input class="bm-new" placeholder="新文件夹名，回车创建" />'
    const inp = row.querySelector('input') as HTMLInputElement
    box.prepend(row)
    inp.focus()
    const create = async (): Promise<void> => {
      const name = inp.value.trim()
      if (!name) {
        row.remove()
        return
      }
      try {
        await grantPath(libraryPath(bmDir, name), 'write-dir')
        const res = await studioRequest('api/mkdir', {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ parent: bmDir, name }),
        })
        const r = (await res.json()) as { ok?: boolean; path?: string; reason?: string }
        if (r.ok && r.path) await bmLoad(bmDir) // 留在原目录，新增的会在列表里
        else setStatus(`新建失败：${r.reason || '未知原因'}`)
      } catch (e) {
        setStatus(`新建失败：${e instanceof Error ? e.message : String(e)}`)
      }
    }
    inp.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') void create()
      if (e.key === 'Escape') row.remove()
    })
    inp.addEventListener('blur', () => {
      if (!inp.value.trim()) row.remove()
    })
  }

  // ---------------- 路径设置 / Wilds pak 解包 ----------------
  const pathsPanel = document.getElementById('paths-panel') as HTMLElement | null
  const pathGame = document.getElementById('path-game') as HTMLInputElement | null
  const pathExtract = document.getElementById('path-extract') as HTMLInputElement | null
  const pathsInfo = document.getElementById('paths-info')
  const pathInputs = { game: pathGame, extract: pathExtract }
  const pathEdits = new Map<string, HTMLInputElement>()
  let pathsReadVersion = 0
  const savePaths = document.getElementById('btn-save-paths') as HTMLButtonElement | null
  for (const [key, input] of Object.entries(pathInputs)) {
    input?.addEventListener('input', () => pathEdits.set(key, input))
  }
  const pakSummary = document.getElementById('pak-summary')
  const pakQuery = document.getElementById('pak-query') as HTMLInputElement | null
  const pakResult = document.getElementById('pak-result')

  async function loadPaths(): Promise<void> {
    if (!serverOk) return
    const version = ++pathsReadVersion
    try {
      const res = await studioRequest('api/paths', { cache: 'no-store' })
      const data = await res.json()
      if (!res.ok) throw new Error(data?.error || `HTTP ${res.status}`)
      if (!data || typeof data !== 'object' || Array.isArray(data)) throw new Error('目录数据格式无效')
      if (version !== pathsReadVersion) return
      for (const [key, input] of Object.entries(pathInputs)) {
        if (input && !pathEdits.has(key)) input.value = typeof data[key] === 'string' ? data[key] : ''
      }
      if (pathsInfo) pathsInfo.textContent = ''
    } catch (e) {
      if (version === pathsReadVersion && pathsInfo) pathsInfo.textContent = '读取失败：' + String(e)
    }
  }

  // ---------------- 模型列表下拉 ----------------
  const glbPick = document.getElementById('glb-pick') as HTMLSelectElement | null

  async function fillGlbPick(): Promise<void> {
    if (!glbPick || !serverOk) return
    try {
      // 模型列表始终读取程序默认的 GLB 目录，不再使用旧 MHWS 模型目录字段。
      const dir = await ensureModelRoot()
      const r = await studioJson<{ models?: { path: string; name: string; bytes: number }[] }>('api/glb-models' + (dir ? `?dir=${encodeURIComponent(dir)}` : ''),
        { cache: 'no-store' })
      const keep = glbPick.value
      glbPick.innerHTML = '<option value="">模型列表…</option>'
      for (const m of (r.models || [])) {
        const o = document.createElement('option')
        o.value = m.path
        o.textContent = `${m.name}（${(m.bytes / 1048576).toFixed(0)} MB）`
        glbPick.appendChild(o)
      }
      if (keep) glbPick.value = keep
    } catch (e) {
      console.warn('模型列表加载失败', e)
    }
  }

  // 每次展开都重新读取 GLB 目录；导出/改名/外部新增文件后不必刷新页面。
  glbPick?.addEventListener('focus', () => { void fillGlbPick() })
  glbPick?.addEventListener('change', () => {
    const p = glbPick.value
    if (!p) return
    const cvOut = document.getElementById('cv-out') as HTMLInputElement | null
    if (cvOut) cvOut.value = p
    document.getElementById('btn-cv-preview')?.click()
  })

  // ---------------- 代际选项卡（MHW / MHR / MHWS） ----------------
  type GenId = 'mhw' | 'mhr' | 'mhws'
  const GEN_TAB_KEY = 'motion-gen-tab'
  const genTabs = Array.from(document.querySelectorAll<HTMLButtonElement>('.gen-tab'))
  const genPanes: Record<GenId, HTMLElement | null> = {
    mhw: document.getElementById('pane-mhw'),
    mhr: document.getElementById('pane-mhr'),
    mhws: document.getElementById('pane-mhws'),
  }
  let activeGen: GenId = 'mhws'
  try {
    const saved = localStorage.getItem(GEN_TAB_KEY)
    if (saved === 'mhw' || saved === 'mhr' || saved === 'mhws') activeGen = saved
  } catch { /* 隐私模式忽略 */ }

  // MHW / MHR 的目录走 /api/config 的独立字段，和 Wilds 的 /api/paths 互不影响
  const genPathInputs: Record<string, HTMLInputElement | null> = {
    'mhw-game-dir': document.getElementById('mhw-game') as HTMLInputElement | null,
    'mhw-extract-dir': document.getElementById('mhw-extract') as HTMLInputElement | null,
    'mhr-game-dir': document.getElementById('mhr-game') as HTMLInputElement | null,
    'mhr-extract-dir': document.getElementById('mhr-extract') as HTMLInputElement | null,
  }
  const genPathInfo: Record<'mhw' | 'mhr', HTMLElement | null> = {
    mhw: document.getElementById('mhw-paths-info'),
    mhr: document.getElementById('mhr-paths-info'),
  }
  let genPathsLoaded = false
  async function loadGenPaths(force = false): Promise<void> {
    if (!serverOk || (genPathsLoaded && !force)) return
    try {
      const cfg = await readStudioConfig()
      for (const [key, input] of Object.entries(genPathInputs)) {
        if (input && !input.dataset.dirty && typeof cfg?.[key] === 'string') {
          input.value = cfg[key] as string
        }
      }
      genPathsLoaded = true
    } catch { /* 读取失败保留输入框现有值 */ }
  }
  for (const input of Object.values(genPathInputs)) {
    input?.addEventListener('input', () => { input.dataset.dirty = '1' })
  }
  async function saveGenPaths(which: 'mhw' | 'mhr'): Promise<void> {
    const info = genPathInfo[which]
    if (!serverOk) {
      if (info) info.textContent = '需要本地服务（python tools/motion_studio.py）'
      return
    }
    const keys = which === 'mhw'
      ? ['mhw-game-dir', 'mhw-extract-dir']
      : ['mhr-game-dir', 'mhr-extract-dir']
    const payload: Record<string, string> = {}
    for (const key of keys) {
      const input = genPathInputs[key]
      if (input) payload[key] = input.value.trim()
    }
    const btn = document.getElementById(`btn-save-paths-${which}`) as HTMLButtonElement | null
    if (btn) btn.disabled = true
    try {
      await writeStudioConfig(payload)
      for (const key of keys) {
        const input = genPathInputs[key]
        if (input) delete input.dataset.dirty
      }
      if (info) info.textContent = '已保存'
    } catch (e) {
      if (info) info.textContent = '保存失败：' + (e instanceof Error ? e.message : String(e))
    } finally {
      if (btn) btn.disabled = false
    }
  }
  document.getElementById('btn-save-paths-mhw')?.addEventListener('click', () => void saveGenPaths('mhw'))
  document.getElementById('btn-save-paths-mhr')?.addEventListener('click', () => void saveGenPaths('mhr'))

  function renderGenTabs(): void {
    const open = Boolean(pathsPanel && !pathsPanel.hidden)
    for (const tab of genTabs) {
      const on = tab.dataset.gen === activeGen
      tab.classList.toggle('active', on && open)
      tab.setAttribute('aria-selected', on ? 'true' : 'false')
    }
    for (const gen of ['mhw', 'mhr', 'mhws'] as GenId[]) {
      const pane = genPanes[gen]
      if (pane) pane.hidden = gen !== activeGen
    }
  }

  function openGenTab(gen: GenId, toggle = true): void {
    if (!pathsPanel) return
    const wasOpen = !pathsPanel.hidden
    if (toggle && wasOpen && activeGen === gen) {
      pathsPanel.hidden = true
    } else {
      activeGen = gen
      pathsPanel.hidden = false
      try { localStorage.setItem(GEN_TAB_KEY, gen) } catch { /* 隐私模式忽略 */ }
    }
    renderGenTabs()
    if (!pathsPanel.hidden) {
      void loadPaths()
      void loadGenPaths(true)
    }
  }
  for (const tab of genTabs) {
    tab.addEventListener('click', () => {
      const gen = tab.dataset.gen as GenId
      if (gen === 'mhw' || gen === 'mhr' || gen === 'mhws') openGenTab(gen)
    })
  }
  renderGenTabs()

  savePaths?.addEventListener('click', async () => {
    if (!serverOk) {
      if (pathsInfo) pathsInfo.textContent = '需要本地服务（python tools/motion_studio.py）'
      return
    }
    if (!pathEdits.size) {
      if (pathsInfo) pathsInfo.textContent = '没有待保存的目录修改'
      return
    }
    const body = Object.fromEntries(Array.from(pathEdits, ([key, input]) => [key, input.value.trim()]))
    const version = ++pathsReadVersion
    savePaths.disabled = true
    try {
      const res = await studioRequest('api/paths', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      })
      const result = await res.json()
      if (!res.ok || result?.ok !== true) throw new Error(result?.error || `HTTP ${res.status}`)
      for (const [key, input] of pathEdits) {
        if (body[key] === input.value.trim()) pathEdits.delete(key)
      }
      if (version === pathsReadVersion) {
        for (const [key, input] of Object.entries(pathInputs)) {
          if (input && !pathEdits.has(key) && typeof result.paths?.[key] === 'string') input.value = result.paths[key]
        }
      }
      if (pathsInfo) pathsInfo.textContent = pathEdits.size ? '仍有目录待保存' : '已保存'
    } catch (e) {
      if (pathsInfo) pathsInfo.textContent = '保存失败：' + String(e)
    } finally {
      savePaths.disabled = false
    }
  })

  // ---------------- 自动填充目录（游戏目录自动检测 + 默认解包目录） ----------------
  async function autoFillGenPaths(): Promise<void> {
    if (!serverOk) return
    const gens: Array<'mhw' | 'mhr' | 'mhws'> = ['mhw', 'mhr', 'mhws']
    for (const gen of gens) {
      const gameInput = gen === 'mhws' ? pathGame : genPathInputs[`${gen}-game-dir`]
      const extractInput = gen === 'mhws' ? pathExtract : genPathInputs[`${gen}-extract-dir`]
      try {
        // 默认解包目录：MH-studio/MH/{MHW|MHR|MHWS}
        if (extractInput && !extractInput.value.trim() && !extractInput.dataset.dirty) {
          const er = await studioJson(`api/default-extract-dir?gen=${gen}`,
            { cache: 'no-store' }) as Record<string, unknown>
          if (er?.dir) {
            extractInput.value = String(er.dir)
            extractInput.dispatchEvent(new Event('input'))
          }
        }
        // 游戏目录：自动在 Steam 库 / 常见盘符里找
        if (gameInput && !gameInput.value.trim() && !gameInput.dataset.dirty) {
          const ar = await studioJson(`api/detect-game-auto?gen=${gen}`,
            { cache: 'no-store' }) as Record<string, unknown>
          const cand = (ar?.candidates as Array<Record<string, unknown>> || [])[0]
          if (cand?.path) {
            gameInput.value = String(cand.path)
            gameInput.dispatchEvent(new Event('input'))
          }
        }
      } catch { /* 单个代际失败不影响其它 */ }
    }
    // 目录填完后，自动加载三个代际的怪物表（无需手动点「加载怪物表」）。
    // MHW 走 chunk 索引（需游戏目录 + oodle dll），MHR/MHWS 走内置 list。
    // 这些接口计入后端的 2 个重任务并发名额，逐表等待完成，避免第三个请求被 503。
    const scans: Array<[string, string, string]> = [
      ['btn-enemy-scan', 'enemy-grid', 'enemy-info'],
      ['btn-mhw-enemy-scan', 'mhw-enemy-grid', 'mhw-enemy-info'],
      ['btn-mhr-enemy-scan', 'mhr-enemy-grid', 'mhr-enemy-info'],
    ]
    for (const [btnId, gridId, infoId] of scans) {
      const button = document.getElementById(btnId)
      if (!button) continue
      button.click()
      for (let i = 0; i < 300; i++) {
        await new Promise((resolve) => setTimeout(resolve, 100))
        const grid = document.getElementById(gridId)
        if (grid?.querySelector('label')) break
        if ((document.getElementById(infoId)?.textContent || '').startsWith('失败：')) break
      }
    }
  }

  // ---------------- 游戏目录检测 ----------------
  const verdictText: Record<string, string> = {
    game: '✅ 游戏安装目录', extract: '📦 解包目录', both: '游戏+解包', none: '未识别',
  }
  async function detectGameDir(gen: 'mhw' | 'mhr' | 'mhws',
      input: HTMLInputElement | null, info: HTMLElement | null,
      btn: HTMLButtonElement | null): Promise<void> {
    let dir = input?.value.trim() || ''
    if (!serverOk) {
      if (info) info.textContent = '需要本地服务（python tools/motion_studio.py）'
      return
    }
    if (!dir) {
      // 输入框为空：自动在 Steam 库 / 常见盘符里找游戏目录
      if (info) info.textContent = '自动检测游戏目录…'
      try {
        const ar = await studioJson(`api/detect-game-auto?gen=${gen}`,
          { cache: 'no-store' }) as Record<string, unknown>
        const cand = (ar?.candidates as Array<Record<string, unknown>> || [])[0]
        if (!cand?.path) {
          if (info) info.textContent = '没找到游戏目录，请手动填写'
          return
        }
        dir = String(cand.path)
        if (input) { input.value = dir; input.dispatchEvent(new Event('input')) }
      } catch (e) {
        if (info) info.textContent = '自动检测失败：' + String(e)
        return
      }
    }
    if (btn) btn.disabled = true
    if (info) info.textContent = '检测中…'
    try {
      await grantPath(dir, 'read-dir')
      const r = await studioJson(`api/detect-game?gen=${gen}&dir=${encodeURIComponent(dir)}`,
        { cache: 'no-store' }) as Record<string, unknown>
      if (!r?.ok) {
        if (info) info.textContent = '检测失败：' + (String(r?.error || '') || '未知错误')
      } else if (info) {
        const marks = Array.isArray(r.markers) ? (r.markers as string[]).join('、') : ''
        info.textContent = `${verdictText[String(r.verdict)] || String(r.verdict)}：` +
          `${String(r.hint || '')}${marks ? '（' + marks + '）' : ''}`
      }
    } catch (e) {
      if (info) info.textContent = '检测失败：' + String(e)
    } finally {
      if (btn) btn.disabled = false
    }
  }
  document.getElementById('btn-detect-game')?.addEventListener('click', () =>
    void detectGameDir('mhws', pathGame, pathsInfo,
      document.getElementById('btn-detect-game') as HTMLButtonElement | null))
  document.getElementById('btn-detect-game-mhw')?.addEventListener('click', () =>
    void detectGameDir('mhw', genPathInputs['mhw-game-dir'], genPathInfo.mhw,
      document.getElementById('btn-detect-game-mhw') as HTMLButtonElement | null))
  document.getElementById('btn-detect-game-mhr')?.addEventListener('click', () =>
    void detectGameDir('mhr', genPathInputs['mhr-game-dir'], genPathInfo.mhr,
      document.getElementById('btn-detect-game-mhr') as HTMLButtonElement | null))

  document.getElementById('btn-scan-paks')?.addEventListener('click', async () => {
    const game = pathGame?.value.trim() || ''
    if (!game) {
      if (pakSummary) pakSummary.textContent = '先填游戏目录'
      return
    }
    if (pakSummary) pakSummary.textContent = '扫描中…（首次约 6~7 秒，之后走缓存）'
    try {
      await grantPath(game, 'read-dir')
      const r = await studioJson<{ paks?: unknown[] }>(`api/paks?dir=${encodeURIComponent(game)}`, { cache: 'no-store' })
      if (pakSummary) {
        pakSummary.textContent = r.ok
          ? `${(r.paks || []).length} 个 pak / ${r.entries} 条 / ${r.secs}s`
          : '扫描失败：' + (r.error || '')
      }
    } catch (e) {
      if (pakSummary) pakSummary.textContent = '扫描失败：' + String(e)
    }
  })

  async function pakFind(): Promise<void> {
    const game = pathGame?.value.trim() || ''
    const q = pakQuery?.value.trim() || ''
    if (!game || !q) {
      if (pakResult) pakResult.textContent = '先填游戏目录和资产路径'
      return
    }
    try {
      await grantPath(game, 'read-dir')
      const r = await studioJson(`api/pak-find?dir=${encodeURIComponent(game)}&path=${encodeURIComponent(q)}`,
        { cache: 'no-store' })
      if (pakResult) {
        pakResult.textContent = r.ok
          ? `${r.path}\n来自 ${r.pak} · offset ${r.offset} · 存储 ${r.storedBytes} 字节 / 解压 ${r.sizeBytes} 字节`
          : '未找到：' + (r.error || '')
      }
    } catch (e) {
      if (pakResult) pakResult.textContent = '查找失败：' + String(e)
    }
  }

  document.getElementById('btn-pak-find')?.addEventListener('click', () => void pakFind())

  // ---------------- 按怪物解包 ----------------
  const enemySearch = document.getElementById('enemy-search') as HTMLInputElement | null
  const enemyGrid = document.getElementById('enemy-grid')
  const enemyInfo = document.getElementById('enemy-info')
  const enemyCount = document.getElementById('enemy-count')
  const enemyLog = document.getElementById('enemy-log')

  let enemyRows: Array<Record<string, unknown>> = []
  const btnConvertCh90 = document.getElementById('btn-convert-ch90') as HTMLButtonElement | null
  let convertChar = 'ch90'
  let convertCid = ''
  let convertExtractDir = ''
  let convertSubdir = '0000'
  let convertEm = ''
  let convertVariant = ''
  let convertDefaultName = ''
  const wildsSubdirOf = (variant: string): string => {
    const v = String(variant || '0').replace(/[^0-9]/g, '')
    if (!v || v === '0' || v === '00') return '0000'
    return (v.length >= 2 ? v.slice(0, 2) : v.padStart(2, '0')) + '00'
  }
  const isWildsCharacterMeshPath = (path: string): boolean =>
    /(?:^|[\\/])Art[\\/]Model[\\/]Character[\\/]ch\d{2,3}[\\/]\d{3}[\\/]\d{4}[\\/]/i.test(path)

  // MHWS 解包后按钮始终可见；不可转换时禁用并写明原因，避免用户只看到「没有按钮」。
  function setConvertCh90ButtonState(
    state: 'hidden' | 'checking' | 'ready' | 'prep' | 'blocked',
    reason = '',
  ): void {
    if (!btnConvertCh90) return
    btnConvertCh90.dataset.convertState = state
    btnConvertCh90.hidden = state === 'hidden'
    btnConvertCh90.disabled = state === 'checking' || state === 'blocked'
    btnConvertCh90.textContent =
      state === 'blocked' ? '无法转换 GLB' :
      state === 'checking' ? '检查转换条件…' : '转换为 GLB'
    btnConvertCh90.title = state === 'blocked' ? reason : ''
  }

  async function refreshMhwsConvertState(): Promise<void> {
    if (!convertCid) {
      const reason =
        '无法转换为 GLB：提取到的不是 Art/Model/Character/ch<类别>/<编号>/<变体>/ 下的角色主模型' +
        '（可能是 VFX 网格或未分配角色的模型）'
      setConvertCh90ButtonState('blocked', reason)
      if (enemyLog) enemyLog.textContent += `\n${reason}`
      return
    }
    setConvertCh90ButtonState('checking')
    try {
      const stateQs =
        `char=${encodeURIComponent(convertChar)}&id=${encodeURIComponent(convertCid)}&subdir=${encodeURIComponent(convertSubdir)}` +
        `&em=${encodeURIComponent(convertEm)}&variant=${encodeURIComponent(convertVariant)}` +
        `&dir=${encodeURIComponent(convertExtractDir)}`
      const st = await studioJson(`api/convert-state?${stateQs}`,
        { cache: 'no-store' }) as Record<string, unknown>
      if (st.ok && (st.ready || st.canPrep)) {
        setConvertCh90ButtonState(st.ready ? 'ready' : 'prep')
        if (enemyLog) {
          enemyLog.textContent += st.ready
            ? `\n前置齐全，可直接转换`
            : `\n可直接转换（首次会先自动生成材质与贴图，较慢）`
        }
      } else {
        const missing = Array.isArray(st.missing) ? (st.missing as string[]).join('、') : ''
        let reason = String(st.error || missing || '缺少前置文件')
        if (st.ok === false) reason = `检查转换条件失败：${reason}`
        else {
          reason = `还不能转换为 GLB：${reason}`
          if (!st.canPrep) reason += '（且缺少可自动准备的 mdf2 或贴图）'
        }
        setConvertCh90ButtonState('blocked', reason)
        if (enemyLog) enemyLog.textContent += `\n${reason}`
      }
    } catch (e) {
      const reason = `检查转换条件失败：${e instanceof Error ? e.message : String(e)}`
      setConvertCh90ButtonState('blocked', reason)
      if (enemyLog) enemyLog.textContent += `\n${reason}`
    }
  }

  let mhwsPickToken = 0

  async function applyMhwsSelection(row: Record<string, unknown>, token: number): Promise<void> {
    const em = String(row.em || '')
    const variant = String(row.variant || '00')
    const out = pathExtract?.value.trim() || ''
    const label = `${em}${variant !== '00' ? ' · ' + variant : ''}`
    convertChar = 'ch90'
    convertCid = ''
    convertExtractDir = ''
    convertSubdir = '0000'
    convertEm = ''
    convertVariant = ''
    convertDefaultName = ''
    setConvertCh90ButtonState('hidden')
    if (!em || !out) {
      if (enemyLog) enemyLog.textContent = !out
        ? '先在「目录设置」里填解包目录'
        : `${label}：缺少怪物编号`
      return
    }
    try {
      await grantPath(out, 'read-dir')
    } catch {
      if (token === mhwsPickToken && enemyLog) {
        enemyLog.textContent = `${label}：未解包，点「解包选中怪物」开始解包`
      }
      return
    }
    if (enemyLog) enemyLog.textContent = `${label}：检查是否已解包…`
    try {
      const qs = `gen=mhws&dir=${encodeURIComponent(out)}` +
        `&em=${encodeURIComponent(em)}&variant=${encodeURIComponent(variant)}`
      const st = await studioJson(`api/unpack/enemy-state?${qs}`,
        { cache: 'no-store' }) as Record<string, unknown>
      if (token !== mhwsPickToken) return
      if (!st?.unpacked) {
        if (enemyLog) enemyLog.textContent = `${label}：未解包，点「解包选中怪物」开始解包`
        return
      }
      const meshPath = String(st.meshPath || '')
      convertChar = String(st.char || 'ch90') || 'ch90'
      convertCid = String(st.cid || '')
      convertSubdir = String(st.subdir || '0000') || '0000'
      convertExtractDir = out
      convertEm = em
      convertVariant = variant
      convertDefaultName = String(row.defaultName || '') || defaultMonsterName(em, variant)
      if (enemyLog) enemyLog.textContent = `已解包：${meshPath}\n已切换到转换 GLB 源路径，可直接转换`
      await refreshMhwsConvertState()
    } catch (e) {
      if (token !== mhwsPickToken) return
      if (enemyLog) enemyLog.textContent = `${label}：检查解包状态失败：${e}`
    }
  }

  const enemySpecies = document.getElementById('enemy-species') as HTMLSelectElement | null

  function fillSpecies(): void {
    if (!enemySpecies) return
    const seen = new Set<string>()
    for (const e of enemyRows) {
      const s = String(e.species || '')
      if (s) seen.add(s)
    }
    const keep = enemySpecies.value
    enemySpecies.innerHTML = '<option value="">全部物种</option>'
    for (const s of [...seen].sort()) {
      const o = document.createElement('option')
      o.value = s
      o.textContent = s
      enemySpecies.appendChild(o)
    }
    enemySpecies.value = keep
  }

  function renderEnemies(): void {
    if (!enemyGrid) return
    const q = (enemySearch?.value || '').trim().toLowerCase()
    const sp = enemySpecies?.value || ''
    const sel = new Set<string>()
    enemyGrid.querySelectorAll('input.enemy-pick:checked').forEach((el) => {
      sel.add((el as HTMLInputElement).value)
    })
    enemyGrid.innerHTML = ''
    let shown = 0
    for (const e of enemyRows) {
      if (sp && String(e.species || '') !== sp) continue
      const hay = `${e.enemyId} ${e.id} ${e.em} ${e.variant} ${e.species} ${e.name} ${e.jpName} ${e.category === 'env' ? '环境生物' : ''}`.toLowerCase()
      if (q && !hay.includes(q)) continue
      shown++
      if (shown > 400) break
      const rowId = String(e.id || e.em || '')
      const variant = String(e.variant || '00')
      const category = String(e.category || 'monster')
      const card = document.createElement('label')
      card.style.cssText =
        'display:flex;gap:6px;align-items:center;padding:4px 6px;border-radius:6px;' +
        'background:rgba(255,255,255,.03);cursor:pointer;font-size:12px'
      const cb = document.createElement('input')
      cb.type = 'radio'
      cb.name = 'enemy-pick-mhws'
      cb.className = 'enemy-pick'
      cb.value = rowId
      if (sel.has(cb.value)) cb.checked = true
      card.appendChild(cb)
      const iconPath = String(e.iconPath || '')
      if (iconPath) {
        const img = document.createElement('img')
        img.src = abs(`api/file?path=${encodeURIComponent(iconPath)}`)
        img.width = 34
        img.height = 34
        img.style.cssText = 'border-radius:4px;background:#111;object-fit:cover;flex:0 0 auto'
        img.title = String(e.name || e.enemyId || '')
        card.appendChild(img)
      } else {
        const ph = document.createElement('div')
        ph.textContent = String(e.name || e.em || '?').slice(0, 1)
        ph.style.cssText =
          'width:34px;height:34px;flex:0 0 auto;display:flex;align-items:center;justify-content:center;' +
          'border-radius:4px;background:#111;color:var(--fg-dim);font-size:14px'
        card.appendChild(ph)
      }
      const txt = document.createElement('div')
      txt.style.flex = '1'
      const title = String(e.name || '') || String(e.em || '').toUpperCase()
      const badge = variant !== '00'
        ? `<span class="badge" style="margin-left:4px">变体 ${variant}</span>`
        : (category === 'env' ? '<span class="badge" style="margin-left:4px">环境生物</span>' : '')
      txt.innerHTML =
        `<div style="color:var(--fg)">${title}${badge}</div>` +
        `<div style="opacity:.6;font-size:11px">${e.enemyId || rowId} · ${e.species || (category === 'env' ? '环境生物' : '?')} · ${e.files} 文件</div>`
      card.appendChild(txt)
      enemyGrid.appendChild(card)
    }
    if (enemyCount) enemyCount.textContent = `显示 ${shown} / ${enemyRows.length}`
  }

  document.getElementById('btn-enemy-scan')?.addEventListener('click', async () => {
    if (enemyInfo) enemyInfo.textContent = '解析内置清单…（约 1 秒）'
    try {
      const r = await studioJson<{ enemies?: typeof enemyRows }>('api/enemies', { cache: 'no-store' })
      if (!r.ok) {
        if (enemyInfo) enemyInfo.textContent = '失败：' + (r.error || '')
        return
      }
      enemyRows = r.enemies || []
      if (enemyInfo) enemyInfo.textContent =
        `${r.count} 个怪物 / list ${r.total} 行 / ${r.secs}s（内置清单）`
      fillSpecies()
      renderEnemies()
    } catch (e) {
      if (enemyInfo) enemyInfo.textContent = '失败：' + String(e)
    }
  })

  enemySearch?.addEventListener('input', renderEnemies)
  enemySpecies?.addEventListener('change', renderEnemies)
  enemyGrid?.addEventListener('change', (e) => {
    const target = e.target as HTMLInputElement | null
    if (!target || !target.classList.contains('enemy-pick') || !target.checked) return
    // 单选：显式取消其他选中项，避免浏览器/重渲染导致残留多选
    enemyGrid.querySelectorAll<HTMLInputElement>('input.enemy-pick').forEach((el) => {
      if (el !== target) el.checked = false
    })
    const row = enemyRows.find((x) => String(x.id || x.em || '') === target.value)
    if (!row) return
    const token = ++mhwsPickToken
    void applyMhwsSelection(row, token)
  })

  function enemyKinds(): string[] {
    const arr: string[] = []
    document.querySelectorAll<HTMLInputElement>('input.enemy-kind:checked').forEach((el) => {
      if (el.value) arr.push(el.value)
    })
    return arr
  }

  interface Extracted {
    ok: boolean; done: number; total: number; mesh: string
    missing: string[]; error?: string
  }

  async function extractOne(em: string, variant: string, kinds: string[],
                            onProgress: (done: number, total: number) => void): Promise<Extracted> {
    const game = pathGame?.value.trim() || ''
    const out = pathExtract?.value.trim() || ''
    let offset = 0
    let done = 0
    let total = 0
    let mesh = ''
    const missing: string[] = []
    const LIMIT = 50
    await grantPath(game, 'read-dir')
    await grantPath(out, 'write-dir')
    for (;;) {
      const r = await studioJson('api/enemy-extract', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ em, variant, game, out, kinds, offset, limit: LIMIT }),
      }) as Record<string, unknown>
      if (!r.ok) {
        return { ok: false, done, total, mesh, missing,
                 error: String(r.error || '提取失败') }
      }
      done += Number(r.done || 0)
      total = Number(r.allTotal || r.total || 0)
      if (r.meshPath) {
        const p = String(r.meshPath)
        // 层级：任意 chXX 主体(0000) > chXX 其它变体 > VFX 网格
        const isCh = isWildsCharacterMeshPath(p)
        const isBody = isCh && p.includes('_0000.')
        const curCh = isWildsCharacterMeshPath(mesh)
        const curBody = curCh && mesh.includes('_0000.')
        if (!mesh) mesh = p
        else if (isBody && !curBody) mesh = p
        else if (isCh && !curCh) mesh = p
      }
      onProgress(done, total)
      for (const m of ((r.missing as string[]) || [])) missing.push(m)
      const remaining = Number(r.remaining || 0)
      if (!remaining) break
      offset = Number(r.nextOffset || 0)
    }
    return { ok: done > 0, done, total, mesh, missing, error: done ? undefined : '没有提取到所选资源' }
  }

  document.getElementById('btn-enemy-extract')?.addEventListener('click', async () => {
    const picked: string[] = []
    enemyGrid?.querySelectorAll('input.enemy-pick:checked').forEach((el) => {
      picked.push((el as HTMLInputElement).value)
    })
    if (!picked.length) {
      if (enemyLog) enemyLog.textContent = '先选择一只怪物'
      return
    }
    const game = pathGame?.value.trim() || ''
    const out = pathExtract?.value.trim() || ''
    if (!game || !out) {
      if (enemyLog) enemyLog.textContent = '先在「目录设置」里填游戏目录和解包目录'
      return
    }
    const kinds = enemyKinds()
    if (!kinds.length) {
      if (enemyLog) enemyLog.textContent = '至少勾一种文件类型'
      return
    }
    convertChar = 'ch90'
    convertCid = ''
    convertExtractDir = ''
    convertSubdir = '0000'
    convertEm = ''
    convertVariant = ''
    convertDefaultName = ''
    ++mhwsPickToken
    setConvertCh90ButtonState('hidden')
    const bar = document.getElementById('enemy-progress') as HTMLProgressElement | null
    const barText = document.getElementById('enemy-progress-text')
    let doneAll = 0
    let totalAll = 0
    let lastMesh = ''
    let lastId = ''
    let missAll = 0
    const missingAll: string[] = []

    for (const raw of picked) {
      const [em, variant = ''] = raw.split(':')
      if (enemyLog) enemyLog.textContent = `${em}${variant && variant !== '00' ? ' · ' + variant : ''}：解包中…`
      const res = await extractOne(em, variant, kinds, (d, tot) => {
        if (bar) {
          bar.max = Math.max(tot, 1)
          bar.value = d
        }
        if (barText) barText.textContent = `${em} ${variant} ${d}/${tot}`
      })
      if (!res.ok) {
        if (enemyLog) enemyLog.textContent = `${em} 失败：${res.error || ''}`
        missAll += 1
        continue
      }
      doneAll += res.done
      totalAll += res.total
      if (res.mesh) {
        // 多选时优先保留可转换的 chXX 主体，避免 VFX 网格覆盖它。
        if (isWildsCharacterMeshPath(res.mesh) || !isWildsCharacterMeshPath(lastMesh)) {
          lastMesh = res.mesh
          lastId = raw
        }
      }
      for (const m of res.missing) missingAll.push(m)
    }

    if (bar) {
      bar.max = Math.max(totalAll, 1)
      bar.value = doneAll
    }
    if (barText) barText.textContent = `${doneAll}/${totalAll}`
    if (enemyLog) {
      let msg = `完成：${doneAll}/${totalAll} 个文件 → ${out}`
      if (missAll) msg += `（${missAll} 只失败）`
      if (lastMesh) msg += `\n模型：${lastMesh}`
      if (missingAll.length) {
        const head = missingAll.slice(0, 4).join('\n')
        msg += `\n缺失 ${missingAll.length} 个：\n${head}` +
          (missingAll.length > 4 ? `\n…还有 ${missingAll.length - 4} 个` : '')
      }
      enemyLog.textContent = msg
    }
    if (lastMesh) {
      // 把模型路径填进「输出 GLB」旁边的输入框
      const cvOut = document.getElementById('cv-out') as HTMLInputElement | null
      if (cvOut && !cvOut.value.trim()) cvOut.value = lastMesh
      // 从 .../Character/ch90/002/5000/xxx.mesh 里取分类 / cid / subdir
      const mm = lastMesh.match(/Character[\\/](ch\d{2,3})[\\/](\d{3})[\\/](\d{4})[\\/]/i)
      const [pidEm = '', pidVariant = ''] = lastId.split(':')
      const row = enemyRows.find((e) => String(e.id || '') === lastId)
      convertChar = mm ? mm[1].toLowerCase() : 'ch90'
      convertCid = mm ? mm[2] : ''
      convertSubdir = mm ? mm[3] : wildsSubdirOf(pidVariant)
      convertExtractDir = out
      convertEm = pidEm || String(row?.em || '')
      convertVariant = pidVariant || String(row?.variant || '00')
      convertDefaultName = String(row?.defaultName || '') || defaultMonsterName(convertEm, convertVariant)
      await refreshMhwsConvertState()
      setStatus('怪物解包完成')
    } else {
      setConvertCh90ButtonState('hidden')
      setStatus('怪物解包完成')
    }
  })

  // ---- 怪物「转换为 GLB」弹窗：文件名（默认怪物编号）+ 动作多选（默认全部） ----
  const cvNameModal = document.getElementById('cv-name-modal')
  const cvNameInput = document.getElementById('cv-name-input') as HTMLInputElement | null
  const cvNameErr = document.getElementById('cv-name-err')
  const cvNameOk = document.getElementById('cv-name-ok') as HTMLButtonElement | null
  const cvNameCancel = document.getElementById('cv-name-cancel')
  const cvDlgTitle = document.getElementById('cv-dlg-title')
  const cvDlgSub = document.getElementById('cv-dlg-sub')
  const cvActList = document.getElementById('cv-act-list')
  const cvActCount = document.getElementById('cv-act-count')
  const reservedOutputName = /^(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³])$/i

  function cleanCh90Name(raw: string): string {
    const trimmed = raw.trim()
    return trimmed.toLowerCase().endsWith('.glb') ? trimmed.slice(0, -4).trimEnd() : trimmed
  }

  function validateCh90Name(base: string): string {
    if (!base) return '请输入文件名'
    if (base.length > 100) return '文件名过长（最多 100 个字符）'
    if (/[\\/:*?"<>|]/.test(base) || /[\x00-\x1f]/.test(base)) {
      return '文件名不能包含 \\ / : * ? " < > | 或控制字符'
    }
    if (base === '.' || base === '..' || base.startsWith(' ') || /[. ]$/.test(base)) {
      return '文件名首尾不能是空格或点'
    }
    if (reservedOutputName.test(base.split('.')[0].replace(/\s+$/, ''))) {
      return '文件名不能使用系统保留名'
    }
    return ''
  }

  interface DialogClip {
    index: number; name?: string; seconds?: number; loop?: boolean
    dupOf?: number | null; paths?: number
  }
  interface DialogGroup { path: string; label: string; kind: string; clips: DialogClip[] }
  interface ConvertJob {
    kind: 'mhws' | 'mhw' | 'mhr'
    defaultName: string
    em?: string
    variant?: string
    char?: string
    cid?: string
    subdir?: string
    extractDir?: string
    mod3?: string
    dir?: string
    mesh?: string
    mdf?: string
    texRoot?: string
    physics?: string
    motionDir?: string
    motlist?: string
    button?: HTMLButtonElement | null
    logEl?: HTMLElement | null
  }
  let dlgJob: ConvertJob | null = null
  let dlgGroups: DialogGroup[] = []
  let dlgPicked = new Set<string>()
  let dlgScanToken = 0

  function closeCh90NameModal(): void {
    if (cvNameModal) cvNameModal.hidden = true
    dlgJob = null
    dlgScanToken += 1
  }

  function updateDialogPicked(): void {
    const total = dlgGroups.reduce((n, g) => n + g.clips.length, 0)
    if (cvActCount) {
      cvActCount.textContent = total ? `已选 ${dlgPicked.size} / ${total} 个动作` : '（没有可用的动作）'
    }
  }

  function renderDialogActions(): void {
    if (!cvActList) return
    cvActList.innerHTML = ''
    dlgGroups.forEach((group, gi) => {
      const head = document.createElement('div')
      head.className = 'cv-act-group'
      head.textContent = `${group.label || group.path}（${group.clips.length} 个动作）`
      cvActList.appendChild(head)
      group.clips.forEach((clip, ci) => {
        const key = `${gi}:${ci}`
        const label = document.createElement('label')
        const cb = document.createElement('input')
        cb.type = 'checkbox'
        cb.checked = dlgPicked.has(key)
        cb.dataset.key = key
        const idx = document.createElement('span')
        idx.className = 'idx'
        idx.textContent = `#${clip.index}`
        const meta = document.createElement('span')
        const namePart = clip.name ? `${clip.name} · ` : ''
        meta.textContent = namePart + `${Number(clip.seconds || 0).toFixed(2)}s` +
          (clip.loop ? ' · 循环' : '') +
          (clip.dupOf != null ? ` · 重复 #${clip.dupOf}` : '')
        label.append(cb, idx, meta)
        if (clip.dupOf != null) label.classList.add('dup')
        cb.addEventListener('change', () => {
          if (cb.checked) dlgPicked.add(key)
          else dlgPicked.delete(key)
          label.classList.toggle('on', cb.checked)
          updateDialogPicked()
        })
        label.classList.toggle('on', cb.checked)
        cvActList.appendChild(label)
      })
    })
    updateDialogPicked()
  }

  function setAllDialogActions(on: boolean): void {
    if (!cvActList) return
    dlgPicked.clear()
    cvActList.querySelectorAll<HTMLInputElement>('input[type=checkbox]').forEach((cb) => {
      cb.checked = on
      cb.parentElement?.classList.toggle('on', on)
      if (on) dlgPicked.add(String(cb.dataset.key))
    })
    updateDialogPicked()
  }

  function dialogClips(): Array<{ mot: string; index: number }> {
    const out: Array<{ mot: string; index: number }> = []
    for (const key of dlgPicked) {
      const [gi, ci] = key.split(':').map(Number)
      const group = dlgGroups[gi]
      const clip = group?.clips[ci]
      if (group && clip) out.push({ mot: group.path, index: clip.index })
    }
    out.sort((a, b) => a.mot.localeCompare(b.mot) || a.index - b.index)
    return out
  }

  function dialogAnimSpecs(): string[] {
    const out: string[] = []
    for (const key of dlgPicked) {
      const [gi, ci] = key.split(':').map(Number)
      const group = dlgGroups[gi]
      const clip = group?.clips[ci]
      if (!group || !clip) continue
      const set = group.label || group.path.split(/[\\/]/).slice(-2, -1)[0] || 'anim'
      out.push(`${set}#${clip.index}:${clip.index}@${group.path}`)
    }
    return out
  }

  async function openConvertDialog(job: ConvertJob): Promise<void> {
    if (!cvNameModal || !cvNameInput) return
    dlgJob = job
    const token = ++dlgScanToken
    dlgGroups = []
    dlgPicked.clear()
    if (cvDlgTitle) cvDlgTitle.textContent = '转换为 GLB'
    if (cvDlgSub) cvDlgSub.textContent = job.em ? `${job.em.toUpperCase()}${job.variant ? ' · ' + job.variant : ''}` : ''
    cvNameInput.value = job.defaultName || ''
    if (cvNameErr) cvNameErr.textContent = ''
    if (cvActList) cvActList.innerHTML = '<div class="cv-act-group">正在扫描动作文件夹…</div>'
    if (cvActCount) cvActCount.textContent = ''
    cvNameModal.hidden = false
    requestAnimationFrame(() => {
      cvNameInput.focus()
      cvNameInput.select()
    })
    const payload: Record<string, string> = { gen: job.kind }
    if (job.kind === 'mhw') {
      payload.mod3 = job.mod3 || ''
    } else if (job.motionDir) {
      payload.dir = job.motionDir
    } else {
      // 没给具体动作文件夹：后端按解包根目录 + 编号推标准目录
      payload.root = job.extractDir || ''
      payload.em = job.em || ''
      payload.variant = job.variant || '00'
    }
    try {
      if (job.kind === 'mhw' && job.mod3) await grantPath(job.mod3, 'read-file')
      else if (job.kind !== 'mhw') {
        const target = job.motionDir || job.extractDir || ''
        if (target) await grantPath(target, 'read-dir')
      }
      const r = await studioJson('api/scan-actions', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(payload),
      }) as { ok: boolean; error?: string; groups?: DialogGroup[]; errors?: string[] }
      if (token !== dlgScanToken || dlgJob !== job) return
      if (!r?.ok) {
        if (cvActList) {
          cvActList.innerHTML = `<div class="cv-act-group">没有扫描到动作：${r?.error || '（动作文件夹不存在，解包时需勾选「动作」）'}</div>`
        }
        updateDialogPicked()
        return
      }
      dlgGroups = r.groups || []
      if (!dlgGroups.length && r.errors?.length) {
        if (cvActList) {
          cvActList.innerHTML = `<div class="cv-act-group">没有扫描到动作：${r.errors.slice(0, 5).join('；')}</div>`
        }
        updateDialogPicked()
        return
      }
      dlgGroups.forEach((group, gi) => {
        group.clips.forEach((clip, ci) => {
          // 默认全选；MHW 的内容重复条目不再重复勾（同一段动作只嵌一次）
          if (clip.dupOf == null) dlgPicked.add(`${gi}:${ci}`)
        })
      })
      renderDialogActions()
    } catch (e) {
      if (token === dlgScanToken && cvActList) {
        cvActList.innerHTML = `<div class="cv-act-group">扫描动作失败：${e}</div>`
      }
    }
  }

  btnConvertCh90?.addEventListener('click', () => {
    if (!convertCid) return
    void openConvertDialog({
      kind: 'mhws',
      char: convertChar,
      cid: convertCid,
      subdir: convertSubdir,
      extractDir: convertExtractDir,
      em: convertEm,
      variant: convertVariant,
      defaultName: convertDefaultName || defaultMonsterName(convertEm, convertVariant) || (convertChar + '_' + convertCid),
      button: btnConvertCh90,
      logEl: enemyLog,
    })
  })
  cvActList && document.getElementById('cv-act-all')?.addEventListener('click', () => setAllDialogActions(true))
  cvActList && document.getElementById('cv-act-none')?.addEventListener('click', () => setAllDialogActions(false))
  cvNameCancel?.addEventListener('click', closeCh90NameModal)
  cvNameModal?.addEventListener('click', (e) => {
    if (e.target === cvNameModal) closeCh90NameModal()
  })
  cvNameInput?.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault()
      cvNameOk?.click()
    } else if (e.key === 'Escape') {
      e.preventDefault()
      closeCh90NameModal()
    }
  })
  cvNameOk?.addEventListener('click', async () => {
    const job = dlgJob
    if (!job || !cvNameInput || !cvNameOk) return
    const base = cleanCh90Name(cvNameInput.value)
    const nameError = validateCh90Name(base)
    if (nameError) {
      if (cvNameErr) cvNameErr.textContent = nameError
      cvNameInput.focus()
      return
    }
    const clips = dialogClips()
    const specs = job.kind === 'mhw' ? dialogAnimSpecs() : []
    const button = job.button || null
    const logEl = job.logEl || null
    closeCh90NameModal()
    if (button) button.disabled = true
    const oldLabel = button?.textContent || ''
    if (button) button.textContent = '转换中…'
    const writeLog = (text: string): void => { if (logEl) logEl.textContent = text }
    setStatus('正在转换，请稍候…')
    try {
      if (job.kind === 'mhws') {
        writeLog(`转换中…（首次会先准备材质与贴图，可能几分钟）${clips.length ? `\n动作：${clips.length} 段` : ''}`)
        if (job.extractDir) await grantPath(job.extractDir, 'read-dir')
        const r = await studioJson('api/convert-ch90', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            id: job.cid, dir: job.extractDir || '', subdir: job.subdir || '0000',
            char: job.char || 'ch90',
            em: job.em || '', variant: job.variant || '', name: base, clips,
            fullNormal: inputEl('wilds-full-normal').checked,
            texSize: Number(inputEl('cv-tex').value) || 0,
          }),
        }) as Record<string, unknown>
        if (r.ok) {
          const cvOut = document.getElementById('cv-out') as HTMLInputElement | null
          if (cvOut) cvOut.value = String(r.out || '')
          let msg = `已转换：${r.out}（${(Number(r.bytes || 0) / 1048576).toFixed(1)} MB）`
          if (clips.length) msg += `\n动作：${Number(r.clips || clips.length)} 段`
          if (r.physicsOut) msg += `\n物理：${r.physicsOut}`
          writeLog(msg)
          setStatus('转换完成，可直接预览')
          void previewGlb(String(r.out || ''), false, beginModelSelection())
          await fillGlbPick()
          if (glbPick && r.out) glbPick.value = String(r.out)
        } else {
          writeLog('转换失败：' + String(r.error || r.log || '').slice(-800))
          setStatus('转换失败')
        }
      } else if (job.kind === 'mhw') {
        if (!job.dir) throw new Error('缺少 mod3 目录')
        const root = await ensureModelRoot()
        if (!root) throw new Error('读取模型目录失败')
        const outPath = joinPath(root, base + '.glb')
        writeLog(`转换中…（动画 ${specs.length} 段，贴图原尺寸较慢）`)
        await grantPath(job.dir, 'read-dir')
        if (job.mod3) await grantPath(job.mod3, 'read-file')
        await grantPath(outPath, 'write-file')
        const r = await studioJson('api/convert', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            dir: job.dir, out: outPath, animSpecs: specs, ...cvOpts(),
          }),
        }) as Record<string, unknown>
        if (r.ok) {
          const cvOut = document.getElementById('cv-out') as HTMLInputElement | null
          if (cvOut) cvOut.value = String(r.out || outPath)
          writeLog(`已转换：${r.out}（动画 ${specs.length} 段）`)
          setStatus('转换完成，正在预览…')
          const mhwOut = String(r.out || outPath)
          void previewGlb(mhwOut, false, beginModelSelection())
          await fillGlbPick()
          if (glbPick) glbPick.value = mhwOut
        } else {
          writeLog('转换失败：' + String(r.error || r.log || '').slice(-800))
          setStatus('转换失败')
        }
      } else {
        if (!job.mesh) throw new Error('缺少 mesh 路径')
        const root = await ensureModelRoot()
        if (!root) throw new Error('读取模型目录失败')
        const outPath = joinPath(root, base + '.glb')
        // 动作列表为空/未扫到动作时，把解包得到的第一份 motlist 交给后端做单段兜底。
        const useMotlistFallback = clips.length === 0 && Boolean(job.motlist)
        writeLog(`转换中…（${
          clips.length ? `动画 ${clips.length} 段` :
          useMotlistFallback ? '未选动作，使用首个动作兜底' : '仅模型，无动画'
        }）`)
        await grantPath(job.mesh, 'read-file')
        if (job.mdf) await grantPath(job.mdf, 'read-file')
        if (job.texRoot) await grantPath(job.texRoot, 'read-dir')
        if (job.physics) await grantPath(job.physics, 'read-file')
        if (useMotlistFallback && job.motlist) await grantPath(job.motlist, 'read-file')
        await grantPath(outPath, 'write-file')
        const r = await studioJson('api/rise-convert', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            mesh: job.mesh, mdf: job.mdf || '', texRoot: job.texRoot || '',
            ...await riseDependencies(job.texRoot || ''),
            furShells: inputEl('rise-fur-shells').checked,
            shellSize: Number(inputEl('rise-shell-size').value),
            physics: job.physics || '', out: outPath, scale: 1.0, clips,
            motlist: useMotlistFallback ? job.motlist : '',
            clip: 0,
            texSize: Number(inputEl('cv-tex').value) || 0,
          }),
        }) as Record<string, unknown>
        if (r.ok) {
          const risePath = String(r.path || r.out || outPath)
          const riseOut = document.getElementById('rise-out') as HTMLInputElement | null
          if (riseOut) riseOut.value = risePath
          const cvOut = document.getElementById('cv-out') as HTMLInputElement | null
          if (cvOut) cvOut.value = risePath
          const animationCount = typeof r.animations === 'number'
            ? r.animations
            : clips.length || (useMotlistFallback ? 1 : 0)
          let riseMsg = `已转换：${risePath}（动画 ${animationCount} 段${
            animationCount && useMotlistFallback ? '，未选动作时自动使用首个动作' : ''
          }）`
          if (r.physicsSkipped) riseMsg += '\n当前网格没有匹配的 Rise 物理链组，已跳过物理烘焙（无物理版仍可正常使用）'
          if (r.materialInfo) riseMsg += '\n' + String(r.materialInfo)
          writeLog(riseMsg)
          setStatus('转换完成，正在预览…')
          void previewGlb(risePath, false, beginModelSelection())
          await fillGlbPick()
          if (glbPick) glbPick.value = risePath
        } else {
          writeLog('转换失败：' + String(r.error || r.log || '').slice(-800))
          setStatus('转换失败')
        }
      }
    } catch (e) {
      writeLog('转换失败：' + String(e))
      setStatus('转换失败')
    }
    if (button) {
      button.disabled = false
      button.textContent = oldLabel
    }
  })

  // ---------------- MHW / MHR 统一解包（chunk / pak / 按怪物） ----------------
  interface UnpackGen {
    gen: 'mhw' | 'mhr'
    game: HTMLInputElement | null
    extract: HTMLInputElement | null
    scanBtn: HTMLButtonElement | null
    scanSummary: HTMLElement | null
    query: HTMLInputElement | null
    findBtn: HTMLButtonElement | null
    extractBtn: HTMLButtonElement | null
    result: HTMLElement | null
    enemyScanBtn: HTMLButtonElement | null
    enemyInfo: HTMLElement | null
    enemySearch: HTMLInputElement | null
    enemySpecies: HTMLSelectElement | null
    enemyCount: HTMLElement | null
    enemyGrid: HTMLElement | null
    enemyKindClass: string
    enemyProgress: HTMLProgressElement | null
    enemyProgressText: HTMLElement | null
    enemyExtractBtn: HTMLButtonElement | null
    enemyLog: HTMLElement | null
    convertBtn: HTMLButtonElement | null
  }

  function setupUnpackGen(cfg: UnpackGen): void {
    let rows: Array<Record<string, unknown>> = []
    let convertJob: ConvertJob | null = null
    let stateToken = 0
    cfg.convertBtn?.addEventListener('click', () => {
      if (convertJob) void openConvertDialog(convertJob)
    })
    const queryBase = (extra: Record<string, string>): string =>
      Object.entries(extra).filter(([, v]) => v)
        .map(([k, v]) => `${k}=${encodeURIComponent(v)}`).join('&')

    async function applyUnpackedState(rowId: string, token: number): Promise<void> {
      convertJob = null
      if (cfg.convertBtn) cfg.convertBtn.hidden = true
      const row = rows.find((e) => String(e.id || e.em || '') === rowId)
      const [rawEm = '', rawVariant = ''] = rowId.split(':')
      const em = String(row?.em || rawEm)
      const variant = String(row?.variant || rawVariant || '00')
      const out = cfg.extract?.value.trim() || ''
      const label = `${em}${variant && variant !== '00' ? ' · ' + variant : ''}`
      if (!em) return
      if (!out) {
        if (cfg.enemyLog) cfg.enemyLog.textContent = '先在「目录设置」里填解包目录'
        return
      }
      let dirExists = true
      try {
        await grantPath(out, 'read-dir')
      } catch {
        dirExists = false
      }
      if (token !== stateToken) return
      if (!dirExists) {
        if (cfg.enemyLog) cfg.enemyLog.textContent = `${label}：未解包，点「解包选中怪物」开始解包`
        return
      }
      if (cfg.enemyLog) cfg.enemyLog.textContent = `${label}：检查是否已解包…`
      try {
        const qs = queryBase({ gen: cfg.gen, dir: out, em, variant })
        const st = await studioJson(`api/unpack/enemy-state?${qs}`,
          { cache: 'no-store' }) as Record<string, unknown>
        if (token !== stateToken) return
        if (!st?.unpacked) {
          if (cfg.enemyLog) cfg.enemyLog.textContent = `${label}：未解包，点「解包选中怪物」开始解包`
          return
        }
        const defaultName = String(row?.defaultName || '') || defaultMonsterName(em, variant)
        if (cfg.gen === 'mhw') {
          const mod3 = String(st.mod3 || st.meshPath || '')
          const dir = String(st.dir || '') || mod3.replace(/[\\/][^\\/]*$/, '')
          if (!mod3) return
          const cvDirEl = document.getElementById('cv-dir') as HTMLInputElement | null
          if (cvDirEl) cvDirEl.value = dir
          setLastDir('cv-dir', dir)
          await refreshMod3List()
          if (token !== stateToken) return
          if (cvMod3Pick) cvMod3Pick.value = mod3
          convertJob = {
            kind: 'mhw', mod3, dir, em, variant,
            defaultName, button: cfg.convertBtn, logEl: cfg.enemyLog,
          }
          if (cfg.convertBtn) cfg.convertBtn.hidden = false
          if (cfg.enemyLog) cfg.enemyLog.textContent = `已解包：${mod3}\n已切换到转换 GLB 源路径，可直接转换`
        } else {
          const mesh = String(st.meshPath || '')
          if (!mesh) return
          const mdf = String(st.mdfPath || '')
          const motlist = String(st.motlistPath || '')
          const physics = String(st.physics || st.chainPath || '')
          const texRoot = String(st.texRoot || '')
          const meshEl = document.getElementById('rise-mesh') as HTMLInputElement | null
          if (meshEl) meshEl.value = mesh
          const mdfEl = document.getElementById('rise-mdf') as HTMLInputElement | null
          if (mdfEl) mdfEl.value = mdf
          const motEl = document.getElementById('rise-motlist') as HTMLInputElement | null
          if (motEl) motEl.value = motlist
          const phyEl = document.getElementById('rise-physics') as HTMLInputElement | null
          if (phyEl) phyEl.value = physics
          const texRootEl = document.getElementById('rise-texroot') as HTMLInputElement | null
          if (texRootEl) texRootEl.value = texRoot
          motEl?.dispatchEvent(new Event('input'))
          phyEl?.dispatchEvent(new Event('input'))
          convertJob = {
            kind: 'mhr', mesh, mdf, texRoot, physics, motlist,
            em, variant, extractDir: out, motionDir: '',
            defaultName, button: cfg.convertBtn, logEl: cfg.enemyLog,
          }
          if (cfg.convertBtn) cfg.convertBtn.hidden = false
          if (cfg.enemyLog) cfg.enemyLog.textContent = `已解包：${mesh}\n已切换到转换 GLB 源路径，可直接转换`
        }
      } catch (e) {
        if (token !== stateToken) return
        if (cfg.enemyLog) cfg.enemyLog.textContent = `${label}：检查解包状态失败：${e}`
      }
    }

    async function scan(): Promise<void> {
      const game = cfg.game?.value.trim() || ''
      if (!game) {
        if (cfg.scanSummary) cfg.scanSummary.textContent = '先填游戏目录'
        return
      }
      if (cfg.scanSummary) cfg.scanSummary.textContent = '扫描中…'
      try {
        await grantPath(game, 'read-dir')
        const r = await studioJson(`api/unpack/scan?${queryBase({ gen: cfg.gen, dir: game })}`,
          { cache: 'no-store' }) as Record<string, unknown>
        if (!cfg.scanSummary) return
        if (!r.ok) {
          cfg.scanSummary.textContent = '扫描失败：' + String(r.error || '')
          return
        }
        const list = Array.isArray(r.chunks) ? r.chunks : Array.isArray(r.paks) ? r.paks : []
        cfg.scanSummary.textContent =
          `${list.length} 个${cfg.gen === 'mhw' ? ' chunk' : ' pak'} / ${r.entries} 条 / ${r.secs}s`
      } catch (e) {
        if (cfg.scanSummary) cfg.scanSummary.textContent = '扫描失败：' + String(e)
      }
    }
    cfg.scanBtn?.addEventListener('click', () => void scan())

    async function find(): Promise<void> {
      const game = cfg.game?.value.trim() || ''
      const q = cfg.query?.value.trim() || ''
      if (!game || !q) {
        if (cfg.result) cfg.result.textContent = '先填游戏目录和资产路径'
        return
      }
      try {
        await grantPath(game, 'read-dir')
        const r = await studioJson(`api/unpack/find?${queryBase({ gen: cfg.gen, dir: game, path: q })}`,
        { cache: 'no-store' }) as Record<string, unknown>
        if (!cfg.result) return
        if (r.ok) {
          cfg.result.textContent =
            `${r.path}\n来自 ${r.chunk || r.pak} · offset ${r.offset} · ` +
            `存储 ${r.storedBytes} 字节 / 解压 ${r.sizeBytes} 字节`
        } else {
          const sug = Array.isArray(r.suggestions) ? (r.suggestions as string[]) : []
          cfg.result.textContent = '未找到：' + String(r.error || '') +
            (sug.length ? '\n相近路径：\n' + sug.join('\n') : '')
        }
      } catch (e) {
        if (cfg.result) cfg.result.textContent = '查找失败：' + String(e)
      }
    }
    cfg.findBtn?.addEventListener('click', () => void find())

    async function extractSingle(): Promise<void> {
      const game = cfg.game?.value.trim() || ''
      const out = cfg.extract?.value.trim() || ''
      const q = cfg.query?.value.trim() || ''
      if (!game || !out || !q) {
        if (cfg.result) cfg.result.textContent = '需要游戏目录、解包目录和资产路径'
        return
      }
      if (cfg.result) cfg.result.textContent = '提取中…'
      try {
        await grantPath(game, 'read-dir')
        await grantPath(out, 'write-dir')
        const r = await studioJson('api/unpack/extract', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ gen: cfg.gen, dir: game, out, assets: [q] }),
        }) as Record<string, unknown>
        if (!cfg.result) return
        const one = ((r.results as Array<Record<string, unknown>>) || [])[0] || {}
        if (one.ok) {
          cfg.result.textContent = `已提取：${one.out}（${one.bytes} 字节）`
        } else {
          const sug = Array.isArray(one.suggestions) ? (one.suggestions as string[]).join('、') : ''
          cfg.result.textContent = '提取失败：' + String(one.error || r.error || '') + (sug ? `（${sug}）` : '')
        }
      } catch (e) {
        if (cfg.result) cfg.result.textContent = '提取失败：' + String(e)
      }
    }
    cfg.extractBtn?.addEventListener('click', () => void extractSingle())

    function fillSpecies(): void {
      if (!cfg.enemySpecies) return
      const seen = new Set<string>()
      for (const e of rows) {
        const s = String(e.species || '')
        if (s) seen.add(s)
      }
      const keep = cfg.enemySpecies.value
      cfg.enemySpecies.innerHTML = '<option value="">全部物种</option>'
      for (const s of [...seen].sort()) {
        const o = document.createElement('option')
        o.value = s
        o.textContent = s
        cfg.enemySpecies.appendChild(o)
      }
      cfg.enemySpecies.value = keep
    }

    function render(): void {
      const grid = cfg.enemyGrid
      if (!grid) return
      const q = (cfg.enemySearch?.value || '').trim().toLowerCase()
      const speciesFilter = cfg.enemySpecies?.value || ''
      const sel = new Set<string>()
      grid.querySelectorAll('input.enemy-pick:checked').forEach((el) => {
        sel.add((el as HTMLInputElement).value)
      })
      grid.innerHTML = ''
      let shown = 0
      for (const e of rows) {
        const em = String(e.em || '')
        const variant = String(e.variant || '00')
        const category = String(e.category || 'monster')
        const rowId = String(e.id || em)
        const species = String(e.species || (category === 'env' ? '环境生物' : ''))
        if (speciesFilter && species !== speciesFilter) continue
        const hay = `${em} ${rowId} ${variant} ${e.enemyId || ''} ${e.name || ''} ${species}`.toLowerCase() +
          (category === 'env' ? ' 环境生物' : '')
        if (q && !hay.includes(q)) continue
        shown++
        if (shown > 400) break
        const card = document.createElement('label')
        card.style.cssText =
          'display:flex;gap:6px;align-items:center;padding:4px 6px;border-radius:6px;' +
          'background:rgba(255,255,255,.03);cursor:pointer;font-size:12px'
        const cb = document.createElement('input')
        cb.type = 'radio'
        cb.name = `enemy-pick-${cfg.gen}`
        cb.className = 'enemy-pick'
        cb.value = rowId
        if (sel.has(rowId)) cb.checked = true
        card.appendChild(cb)
        const iconPath = String(e.iconPath || '')
        if (iconPath) {
          const img = document.createElement('img')
          img.src = abs(`api/file?path=${encodeURIComponent(iconPath)}`)
          img.width = 34
          img.height = 34
          img.style.cssText = 'border-radius:4px;background:#111;object-fit:cover;flex:0 0 auto'
          img.title = String(e.name || e.enemyId || rowId)
          card.appendChild(img)
        } else {
          const ph = document.createElement('div')
          ph.textContent = String(e.name || em || '?').slice(0, 1)
          ph.style.cssText =
            'width:34px;height:34px;flex:0 0 auto;display:flex;align-items:center;justify-content:center;' +
            'border-radius:4px;background:#111;color:var(--fg-dim);font-size:14px'
          card.appendChild(ph)
        }
        const txt = document.createElement('div')
        txt.style.flex = '1'
        const kindText = Object.entries((e.kinds as Record<string, number>) || {})
          .slice(0, 3).map(([k, n]) => `${k}×${n}`).join(' ')
        const title = e.name ? String(e.name) : em.toUpperCase()
        const badge = variant !== '00'
          ? `<span class="badge" style="margin-left:4px">变体 ${variant}</span>`
          : (category === 'env' ? '<span class="badge" style="margin-left:4px">环境生物</span>' : '')
        const sp = species || (category === 'env' ? '环境生物' : '?')
        txt.innerHTML =
          `<div style="color:var(--fg)">${title}${badge}</div>` +
          `<div style="opacity:.6;font-size:11px">${e.enemyId || rowId} · ${sp} · ${e.files} 文件${kindText ? ' · ' + kindText : ''}</div>`
        card.appendChild(txt)
        grid.appendChild(card)
      }
      if (cfg.enemyCount) cfg.enemyCount.textContent = `显示 ${shown} / ${rows.length}`
    }
    cfg.enemySearch?.addEventListener('input', render)
    cfg.enemySpecies?.addEventListener('change', render)

    cfg.enemyScanBtn?.addEventListener('click', async () => {
      const game = cfg.game?.value.trim() || ''
      if (cfg.gen === 'mhw' && !game) {
        if (cfg.enemyInfo) cfg.enemyInfo.textContent = '先填 MHW 游戏目录'
        return
      }
      if (cfg.enemyInfo) {
        cfg.enemyInfo.textContent = cfg.gen === 'mhw'
          ? '扫描 chunk 索引…（约 1~2 秒）'
          : '解析内置清单…（约 1 秒）'
      }
      try {
        if (cfg.gen === 'mhw') await grantPath(game, 'read-dir')
        const qs = cfg.gen === 'mhw'
          ? queryBase({ gen: cfg.gen, dir: game })
          : queryBase({ gen: cfg.gen })
        const r = await studioJson(`api/unpack/enemies?${qs}`,
          { cache: 'no-store' }) as Record<string, unknown>
        if (!cfg.enemyInfo) return
        if (!r.ok) {
          cfg.enemyInfo.textContent = '失败：' + String(r.error || '')
          return
        }
        rows = (r.enemies as Array<Record<string, unknown>>) || []
        if (!rows.length) {
          cfg.enemyInfo.textContent = '没有找到怪物（MHW 需要 em/emXXX 目录；MHR 需要 enemy/emXXX 路径）'
        } else if (cfg.gen === 'mhw') {
          const chunks = Array.isArray(r.chunks) ? r.chunks.length : 0
          cfg.enemyInfo.textContent = `${r.count} 个怪物 · ${chunks} 个 chunk / ${r.total} 条 / ${r.secs}s`
        } else {
          cfg.enemyInfo.textContent = `${r.count} 个怪物 / list ${r.total} 行 / ${r.secs}s（内置清单）`
        }
        fillSpecies()
        render()
      } catch (e) {
        if (cfg.enemyInfo) cfg.enemyInfo.textContent = '失败：' + String(e)
      }
    })

    function kinds(): string[] {
      const arr: string[] = []
      document.querySelectorAll<HTMLInputElement>(`input.${cfg.enemyKindClass}:checked`).forEach((el) => {
        if (el.value) arr.push(el.value)
      })
      return arr
    }

    async function extractPicked(): Promise<void> {
      const picked: string[] = []
      cfg.enemyGrid?.querySelectorAll('input.enemy-pick:checked').forEach((el) => {
        picked.push((el as HTMLInputElement).value)
      })
      if (!picked.length) {
        if (cfg.enemyLog) cfg.enemyLog.textContent = '先选择一只怪物'
        return
      }
      const game = cfg.game?.value.trim() || ''
      const out = cfg.extract?.value.trim() || ''
      if (!game || !out) {
        if (cfg.enemyLog) cfg.enemyLog.textContent = '先在「目录设置」里填游戏目录和解包目录'
        return
      }
      const wanted = kinds()
      if (!wanted.length) {
        if (cfg.enemyLog) cfg.enemyLog.textContent = '至少勾一种文件类型'
        return
      }
      try {
        await grantPath(game, 'read-dir')
        await grantPath(out, 'write-dir')
      } catch (e) {
        if (cfg.enemyLog) cfg.enemyLog.textContent = '授权失败：' + String(e)
        return
      }
      ++stateToken
      if (cfg.enemyExtractBtn) cfg.enemyExtractBtn.disabled = true
      let doneAll = 0
      let totalAll = 0
      let texturesAdded = 0
      let lastMesh = ''
      let lastOut = ''
      let lastId = ''
      let missAll = 0
      const missingAll: string[] = []
      const extras: Record<string, string> = {}
      try {
        for (const rawId of picked) {
          const [em, variant = ''] = rawId.split(':')
          const label = variant && variant !== '00' ? `${em} · ${variant}` : em
          if (cfg.enemyLog) cfg.enemyLog.textContent = `${label}：解包中…`
          let offset = 0
          let gotMesh = ''
          const emExtras: Record<string, string> = {}
          for (;;) {
            const r = await studioJson('api/unpack/enemy-extract', {
              method: 'POST', headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                gen: cfg.gen, em, variant, dir: game, out, kinds: wanted, offset, limit: 50,
              }),
            }) as Record<string, unknown>
            if (!r.ok) {
              missAll += 1
              if (cfg.enemyLog) cfg.enemyLog.textContent = `${label} 失败：${String(r.error || '')}`
              break
            }
            doneAll += Number(r.done || 0)
            totalAll = Math.max(totalAll, Number(r.allTotal || 0))
            if (r.out) lastOut = String(r.out)
            texturesAdded += Number(r.texturesAdded || 0)
            for (const warning of (r.materialWarnings as string[] || [])) missingAll.push(warning)
            if (r.meshPath) gotMesh = String(r.meshPath)
            for (const key of ['mdfPath', 'motlistPath', 'chainPath']) {
              if (r[key]) emExtras[key] = String(r[key])
            }
            if (cfg.enemyProgress) {
              cfg.enemyProgress.max = Math.max(totalAll, 1)
              cfg.enemyProgress.value = doneAll
            }
            if (cfg.enemyProgressText) cfg.enemyProgressText.textContent = `${label} ${doneAll}/${totalAll}`
            for (const m of ((r.missing as string[]) || [])) missingAll.push(m)
            const remaining = Number(r.remaining || 0)
            if (!remaining) break
            offset = Number(r.nextOffset || 0)
          }
          if (gotMesh) {
            lastMesh = gotMesh
            lastId = rawId
            Object.assign(extras, emExtras)
          }
        }
        if (cfg.enemyLog) {
          let msg = `完成：${doneAll}/${totalAll} 个文件 → ${lastOut || out}`
          if (texturesAdded) msg += `\n已额外补齐 ${texturesAdded} 张材质贴图`
          if (missAll) msg += `（${missAll} 只失败）`
          if (lastMesh) msg += `\n模型：${lastMesh}`
          if (missingAll.length) {
            msg += `\n缺失 ${missingAll.length} 个：\n${missingAll.slice(0, 4).join('\n')}` +
              (missingAll.length > 4 ? `\n…还有 ${missingAll.length - 4} 个` : '')
          }
          cfg.enemyLog.textContent = msg
        }
        const [pidEm = '', pidVariant = ''] = lastId.split(':')
        const lastRow = rows.find((e) => String(e.id || '') === lastId)
        const defaultName = String(lastRow?.defaultName || '') || defaultMonsterName(pidEm, pidVariant)
        convertJob = null
        if (cfg.convertBtn) cfg.convertBtn.hidden = true
        if (cfg.gen === 'mhw') {
          if (lastMesh) {
            const dir = lastMesh.replace(/[\\/][^\\/]*$/, '')
            const cvDir = document.getElementById('cv-dir') as HTMLInputElement | null
            if (cvDir) cvDir.value = dir
            void refreshMod3List().then(() => {
              if (cvMod3Pick && lastMesh) cvMod3Pick.value = lastMesh
            })
            convertJob = {
              kind: 'mhw', mod3: lastMesh, dir, em: pidEm, variant: pidVariant,
              defaultName, button: cfg.convertBtn, logEl: cfg.enemyLog,
            }
            if (cfg.convertBtn) cfg.convertBtn.hidden = false
          }
        } else if (lastMesh) {
          const meshEl = document.getElementById('rise-mesh') as HTMLInputElement | null
          if (meshEl) meshEl.value = lastMesh
          const mdfEl = document.getElementById('rise-mdf') as HTMLInputElement | null
          if (mdfEl && extras.mdfPath) mdfEl.value = extras.mdfPath
          const motEl = document.getElementById('rise-motlist') as HTMLInputElement | null
          if (motEl && extras.motlistPath) motEl.value = extras.motlistPath
          const phyEl = document.getElementById('rise-physics') as HTMLInputElement | null
          if (phyEl && extras.chainPath) phyEl.value = extras.chainPath
          const texRootEl = document.getElementById('rise-texroot') as HTMLInputElement | null
          let texRoot = ''
          if (texRootEl) {
            const m = (lastOut || out).replace(/[\\/]+$/, '').match(/^(.*)[\\/]natives[\\/]STM$/i)
            if (m) {
              texRoot = m[1]
              texRootEl.value = m[1]
            }
          }
          motEl?.dispatchEvent(new Event('input'))
          phyEl?.dispatchEvent(new Event('input'))
          const root = lastOut || out
          convertJob = {
            kind: 'mhr', mesh: lastMesh, mdf: extras.mdfPath || '', texRoot,
            physics: extras.chainPath || '', motlist: extras.motlistPath || '',
            em: pidEm, variant: pidVariant,
            extractDir: root, motionDir: '',
            defaultName, button: cfg.convertBtn, logEl: cfg.enemyLog,
          }
          if (cfg.convertBtn) cfg.convertBtn.hidden = false
        }
        setStatus('怪物解包完成')
      } catch (e) {
        if (cfg.enemyLog) cfg.enemyLog.textContent = '解包失败：' + String(e)
      } finally {
        if (cfg.enemyExtractBtn) cfg.enemyExtractBtn.disabled = false
      }
    }
    cfg.enemyExtractBtn?.addEventListener('click', () => void extractPicked())
    cfg.enemyGrid?.addEventListener('change', (e) => {
      const target = e.target as HTMLInputElement | null
      if (!target || !target.classList.contains('enemy-pick') || !target.checked) return
      // 单选：显式取消其他选中项，避免浏览器/重渲染导致残留多选
      cfg.enemyGrid?.querySelectorAll<HTMLInputElement>('input.enemy-pick').forEach((el) => {
        if (el !== target) el.checked = false
      })
      if (!target.value) return
      const token = ++stateToken
      void applyUnpackedState(target.value, token)
    })
  }

  setupUnpackGen({
    gen: 'mhw',
    game: document.getElementById('mhw-game') as HTMLInputElement | null,
    extract: document.getElementById('mhw-extract') as HTMLInputElement | null,
    scanBtn: document.getElementById('btn-mhw-scan') as HTMLButtonElement | null,
    scanSummary: document.getElementById('mhw-scan-summary'),
    query: document.getElementById('mhw-query') as HTMLInputElement | null,
    findBtn: document.getElementById('btn-mhw-find') as HTMLButtonElement | null,
    extractBtn: document.getElementById('btn-mhw-extract') as HTMLButtonElement | null,
    result: document.getElementById('mhw-result'),
    enemyScanBtn: document.getElementById('btn-mhw-enemy-scan') as HTMLButtonElement | null,
    enemyInfo: document.getElementById('mhw-enemy-info'),
    enemySearch: document.getElementById('mhw-enemy-search') as HTMLInputElement | null,
    enemySpecies: document.getElementById('mhw-enemy-species') as HTMLSelectElement | null,
    enemyCount: document.getElementById('mhw-enemy-count'),
    enemyGrid: document.getElementById('mhw-enemy-grid'),
    enemyKindClass: 'mhw-enemy-kind',
    enemyProgress: document.getElementById('mhw-enemy-progress') as HTMLProgressElement | null,
    enemyProgressText: document.getElementById('mhw-enemy-progress-text'),
    enemyExtractBtn: document.getElementById('btn-mhw-enemy-extract') as HTMLButtonElement | null,
    enemyLog: document.getElementById('mhw-enemy-log'),
    convertBtn: document.getElementById('btn-mhw-enemy-convert') as HTMLButtonElement | null,
  })
  setupUnpackGen({
    gen: 'mhr',
    game: document.getElementById('mhr-game') as HTMLInputElement | null,
    extract: document.getElementById('mhr-extract') as HTMLInputElement | null,
    scanBtn: document.getElementById('btn-mhr-scan-paks') as HTMLButtonElement | null,
    scanSummary: document.getElementById('mhr-pak-summary'),
    query: document.getElementById('mhr-pak-query') as HTMLInputElement | null,
    findBtn: document.getElementById('btn-mhr-pak-find') as HTMLButtonElement | null,
    extractBtn: document.getElementById('btn-mhr-pak-extract') as HTMLButtonElement | null,
    result: document.getElementById('mhr-pak-result'),
    enemyScanBtn: document.getElementById('btn-mhr-enemy-scan') as HTMLButtonElement | null,
    enemyInfo: document.getElementById('mhr-enemy-info'),
    enemySearch: document.getElementById('mhr-enemy-search') as HTMLInputElement | null,
    enemySpecies: document.getElementById('mhr-enemy-species') as HTMLSelectElement | null,
    enemyCount: document.getElementById('mhr-enemy-count'),
    enemyGrid: document.getElementById('mhr-enemy-grid'),
    enemyKindClass: 'mhr-enemy-kind',
    enemyProgress: document.getElementById('mhr-enemy-progress') as HTMLProgressElement | null,
    enemyProgressText: document.getElementById('mhr-enemy-progress-text'),
    enemyExtractBtn: document.getElementById('btn-mhr-enemy-extract') as HTMLButtonElement | null,
    enemyLog: document.getElementById('mhr-enemy-log'),
    convertBtn: document.getElementById('btn-mhr-enemy-convert') as HTMLButtonElement | null,
  })

  // ---------------- 音频（Wwise bank -> wav）----------------
  const enemyAudioInfo = document.getElementById('enemy-audio-info')
  const enemyAudioList = document.getElementById('enemy-audio-list')

  function renderAudio(files: Array<Record<string, unknown>>): void {
    if (!enemyAudioList) return
    enemyAudioList.innerHTML = ''
    for (const f of files) {
      const row = document.createElement('div')
      row.style.cssText = 'display:flex;flex-wrap:wrap;gap:8px;align-items:center;font-size:12px'
      const name = document.createElement('span')
      // 只显示文件名（bank 内的媒体 ID.wav），完整路径放 title
      name.textContent = String(f.name || f.rel || '')
      name.style.cssText = 'width:130px;flex:0 0 130px;opacity:.85;overflow:hidden;text-overflow:ellipsis;white-space:nowrap'
      name.title = String(f.path || '')
      const au = document.createElement('audio')
      au.controls = true
      au.preload = 'none'
      au.style.cssText = 'height:26px;flex:1;min-width:0'
      const fallback = abs(`api/file?path=${encodeURIComponent(String(f.path || ''))}`)
      au.src = typeof f.url === 'string' && f.url.startsWith('/api/audio-file?') ? f.url : fallback
      const error = document.createElement('span')
      error.setAttribute('role', 'status')
      error.style.flexBasis = '100%'
      error.hidden = true
      au.addEventListener('error', async () => {
        error.textContent = '试听失败，音频无法读取或解码'
        error.hidden = false
        const response = await fetch(au.src, { method: 'HEAD', cache: 'no-store' }).catch(() => null)
        if (!au.error) return
        if (response?.status === 404) error.textContent = '试听文件已移除，请重新解包'
        if (response?.status === 401 || response?.status === 403) error.textContent = '试听链接不可用，请刷新音频列表'
      })
      au.addEventListener('canplay', () => { error.hidden = true })
      row.appendChild(name)
      row.appendChild(au)
      row.appendChild(error)
      enemyAudioList.appendChild(row)
    }
  }

  const enemyAudioButton = document.getElementById('btn-enemy-audio') as HTMLButtonElement | null
  enemyAudioButton?.addEventListener('click', async () => {
    const picked: string[] = []
    enemyGrid?.querySelectorAll('input.enemy-pick:checked').forEach((el) => {
      picked.push((el as HTMLInputElement).value)
    })
    if (!picked.length) {
      if (enemyAudioInfo) enemyAudioInfo.textContent = '先选择一只怪物'
      return
    }
    const em = picked[0]
    const game = pathGame?.value.trim() || ''
    if (!game) {
      if (enemyAudioInfo) enemyAudioInfo.textContent = '先在目录设置里填游戏目录'
      return
    }
    enemyAudioButton.disabled = true
    if (enemyAudioInfo) {
      enemyAudioInfo.title = ''
      enemyAudioInfo.textContent = `${em}：解包 + 转码中…（约 30 秒）`
    }
    try {
      await grantPath(game, 'read-dir')
      const r = await studioJson('api/audio-extract', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ em, game }),
      }) as Record<string, unknown>
      const retained = Number(r.retainedWem || 0)
      const retry = retained > 0 ? `保留 ${retained} 段 WEM，可再次解包音频重试` : ''
      if (enemyAudioInfo && retained > 0) enemyAudioInfo.title = String(r.out || '')
      if (!r.ok) {
        renderAudio([])
        if (enemyAudioInfo) enemyAudioInfo.textContent = ['失败：' + String(r.error || ''), retry].filter(Boolean).join('；')
        setStatus(r.stage === 'media' ? '无可试听音频' : '音频处理失败')
        return
      }
      const bankErrors = Array.isArray(r.details)
        ? r.details.filter(detail => detail.error).map(detail => `${detail.bank}（${detail.error}）`)
        : []
      let files = r.files as Array<Record<string, unknown>> | undefined
      if (!Array.isArray(files)) {
        const lst = await studioJson(`api/audio-list?dir=${encodeURIComponent(String(r.out || ''))}`,
          { cache: 'no-store' }) as Record<string, unknown>
        files = (lst.files as Array<Record<string, unknown>>) || []
      }
      renderAudio(files)
      const empty = files.length === 0
      const partial = r.partial === true || bankErrors.length > 0
      if (enemyAudioInfo) {
        const summary = `${partial ? '部分完成：' : ''}${r.banks} 个 bank / ${r.media} 段媒体 / ${r.wav} 段转码成功`
        enemyAudioInfo.textContent = [summary, empty ? '无可试听音频' : '', retry, ...bankErrors].filter(Boolean).join('；')
      }
      setStatus(empty ? '无可试听音频' : partial ? '音频部分完成' : '音频解包完成')
    } catch (e) {
      renderAudio([])
      if (enemyAudioInfo) enemyAudioInfo.textContent = '失败：' + String(e)
      setStatus('音频处理失败')
    } finally {
      enemyAudioButton.disabled = false
    }
  })

  // ---------------- 多动画导出（Wilds motlist）----------------
  const animDir = document.getElementById('anim-dir') as HTMLInputElement | null
  const animMotlist = document.getElementById('anim-motlist') as HTMLSelectElement | null
  const animClips = document.getElementById('anim-clips')
  const animLog = document.getElementById('anim-log')
  const animInfo = document.getElementById('anim-info')

  let animMotlists: Array<{ path: string; rel: string }> = []
  const concatOrder = new Set<number>()
  let animRequest = 0

  function resetAnimClips(): number {
    concatOrder.clear()
    animClips?.replaceChildren()
    return ++animRequest
  }

  function motionOpts(): Record<string, boolean> {
    const get = (id: string): boolean =>
      !!(document.getElementById(id) as HTMLInputElement | null)?.checked
    return {
      keepRootMotion: get('opt-keep-motion'),
      stripRootRot: get('opt-strip-rot'),
      lockHipY: get('opt-lock-hipy'),
    }
  }

  async function loadAnimClips(): Promise<void> {
    const request = resetAnimClips()
    const p = animMotlist?.value || ''
    if (!p || !animClips) return
    try {
      const r = await studioJson<{ clips?: { index: number; name: string; loop: boolean; seconds: number }[] }>(`api/motlist-clips?path=${encodeURIComponent(p)}`,
        { cache: 'no-store' })
      if (request !== animRequest) return
      for (const c of (r.clips || [])) {
        const lab = document.createElement('label')
        lab.style.cssText = 'font-size:12px;white-space:nowrap;cursor:pointer'
        const cb = document.createElement('input')
        cb.type = 'checkbox'
        cb.dataset.idx = String(c.index)
        cb.addEventListener('change', () => {
          if (cb.checked) concatOrder.add(c.index)
          else concatOrder.delete(c.index)
        })
        lab.appendChild(cb)
        lab.appendChild(document.createTextNode(
          ` ${c.name} ` + (c.loop ? '[循环] ' : '') + `${c.seconds}s`))
        animClips.appendChild(lab)
      }
    } catch (e) {
      if (request === animRequest && animLog) animLog.textContent = '读 clip 失败：' + String(e)
    }
  }

  document.getElementById('btn-anim-scan')?.addEventListener('click', async () => {
    const dir = animDir?.value.trim() || ''
    if (!dir) {
      if (animInfo) animInfo.textContent = '先填 motlist 目录'
      return
    }
    const request = resetAnimClips()
    animMotlist?.replaceChildren()
    if (animInfo) animInfo.textContent = '扫描中…'
    try {
      await grantPath(dir, 'read-dir')
      const r = await studioJson<{ motlists?: typeof animMotlists }>(`api/motlists?dir=${encodeURIComponent(dir)}`,
        { cache: 'no-store' })
      if (request !== animRequest) return
      animMotlists = r.motlists || []
      if (animInfo) animInfo.textContent = `${animMotlists.length} 个 motlist`
      if (animMotlist) {
        for (const m of animMotlists) {
          const o = document.createElement('option')
          o.value = m.path
          o.textContent = m.rel
          animMotlist.appendChild(o)
        }
      }
      if (animMotlists.length) await loadAnimClips()
    } catch (e) {
      if (request === animRequest && animInfo) animInfo.textContent = '失败：' + String(e)
    }
  })

  animMotlist?.addEventListener('change', () => void loadAnimClips())

  document.getElementById('btn-anim-concat')?.addEventListener('click', async () => {
    const base = (document.getElementById('anim-base') as HTMLInputElement | null)?.value.trim() || ''
    const out = (document.getElementById('anim-out') as HTMLInputElement | null)?.value.trim() || ''
    const mot = animMotlist?.value || ''
    const fade = Number((document.getElementById('anim-fade') as HTMLInputElement | null)?.value || 0.2)
    const fps = Number((document.getElementById('anim-fps') as HTMLInputElement | null)?.value || 60)
    if (!base || !out || !mot) {
      if (animLog) animLog.textContent = '需要基底 glb、输出路径和 motlist'
      return
    }
    // 取消后重选的片段排到末尾，普通多动画导出仍按列表顺序。
    const picked = Array.from(concatOrder)
    if (picked.length < 2) {
      if (animLog) animLog.textContent = '串联至少要勾 2 个 clip'
      return
    }
    if (animLog) animLog.textContent = `串联 ${picked.length} 段（过渡 ${fade}s / ${fps}fps）…`
    try {
      await grantPath(base, 'read-file')
      await grantPath(out, 'write-file')
      const r = await studioJson<{ durationSeconds: number; bytes: number }>('api/concat-anim', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          base, out, fade, fps, ...motionOpts(),
          clips: picked.map((i) => ({ mot, index: i })),
        }),
      })
      if (animLog) {
        animLog.textContent = r.ok
          ? `已串联：${r.out}（${r.segmentCount} 段，${r.durationSeconds.toFixed(2)} 秒，${(r.bytes / 1048576).toFixed(1)} MB）`
          : '串联失败：\n' + String(r.error || r.log || '').split('\n').slice(-8).join('\n')
      }
      if (r.ok) setStatus('串联动画已导出')
    } catch (e) {
      if (animLog) animLog.textContent = '串联失败：' + String(e)
    }
  })

  document.getElementById('btn-anim-export')?.addEventListener('click', async () => {
    const base = (document.getElementById('anim-base') as HTMLInputElement | null)?.value.trim() || ''
    const out = (document.getElementById('anim-out') as HTMLInputElement | null)?.value.trim() || ''
    const mot = animMotlist?.value || ''
    if (!base || !out || !mot) {
      if (animLog) animLog.textContent = '需要基底 glb、输出路径和 motlist'
      return
    }
    const picked: number[] = []
    animClips?.querySelectorAll('input[type=checkbox]').forEach((el) => {
      const cb = el as HTMLInputElement
      if (cb.checked) picked.push(Number(cb.dataset.idx))
    })
    if (!picked.length) {
      if (animLog) animLog.textContent = '没勾选任何 clip'
      return
    }
    if (animLog) animLog.textContent = `导出 ${picked.length} 个 clip…`
    try {
      await grantPath(base, 'read-file')
      await grantPath(out, 'write-file')
      const r = await studioJson<{ bytes: number }>('api/export-anim', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          base, out, clips: picked.map((i) => ({ mot, index: i })),
          ...motionOpts(),
        }),
      })
      if (animLog) {
        animLog.textContent = r.ok
          ? `已导出：${r.out}（${(r.bytes / 1048576).toFixed(1)} MB）`
          : '导出失败：\n' + String(r.log || '').split('\n').slice(-6).join('\n')
      }
      if (r.ok) setStatus('多动画已导出')
    } catch (e) {
      if (animLog) animLog.textContent = '导出失败：' + String(e)
    }
  })

  document.getElementById('btn-pak-extract')?.addEventListener('click', async () => {
    const game = pathGame?.value.trim() || ''
    const out = pathExtract?.value.trim() || ''
    const q = pakQuery?.value.trim() || ''
    if (!game || !out || !q) {
      if (pakResult) pakResult.textContent = '需要游戏目录、解包目录和资产路径'
      return
    }
    if (pakResult) pakResult.textContent = '提取中…'
    try {
      await grantPath(game, 'read-dir')
      await grantPath(out, 'write-dir')
      const r = await studioJson<{ results?: Record<string, unknown>[] }>('api/pak-extract', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ game, out, assets: [q] }),
      })
      if (pakResult) {
        const one = (r.results || [])[0] || {}
        pakResult.textContent = one.ok
          ? `已提取：${one.out}（${one.bytes} 字节）`
          : '提取失败：' + (one.error || r.error || '')
      }
    } catch (e) {
      if (pakResult) pakResult.textContent = '提取失败：' + String(e)
    }
  })

  $('btn-open-model').addEventListener('click', () => {
    if (!serverOk) {
      setStatus('打开模型需要本地服务（python tools/motion_studio.py）')
      return
    }
    // 默认目录固定为 MH-studio/GLB（bmOpen 的 model 模式会调用 ensureModelRoot）
    void bmOpen('', 'model')
  })

  document.getElementById('btn-open-library')?.addEventListener('click', () => {
    if (!serverOk) {
      setStatus('打开动作库需要本地服务（python tools/motion_studio.py）')
      return
    }
    void bmOpen('', 'library')
  })

  // 脏污层（ColorLayer）强度滑块：实时改 shader uniform reLayerStrength
  const dirtyEl = $('lv-dirty') as HTMLInputElement | null
  if (dirtyEl) {
    dirtyEl.addEventListener('input', () => {
      reLayerStrength = Number(dirtyEl.value)
      const lbl = $('lv-dirty-v')
      if (lbl) lbl.textContent = reLayerStrength.toFixed(2)
      // exe 里没有 DevTools，用状态栏反馈这次是否真的触发了
      setStatus(`脏污层 ${reLayerStrength.toFixed(2)}`)
      let hit = 0
      modelRoot?.traverse((o) => {
        const m = o as THREE.Mesh
        if (!m.isMesh) return
        const mats = Array.isArray(m.material) ? m.material : [m.material]
        for (const mat of mats) {
          const u = (mat.userData as { reUniforms?: { reLayerStrength?: { value: number } } })
            .reUniforms
          if (u?.reLayerStrength) {
            u.reLayerStrength.value = reLayerStrength
            hit++
          }
        }
      })
      if (hit === 0) setStatus('脏污层：当前模型没有 re_layers 材质（需用 export_layered 导出的 glb）')
    })
  }

  $('bm-up').addEventListener('click', () => {
    const p = ($('bm-up') as HTMLButtonElement).dataset.parent || ''
    if (p) void bmLoad(p)
  })
  $('bm-jump').addEventListener('change', (e) => {
    const p = (e.target as HTMLSelectElement).value
    if (p) void bmLoad(p)
  })
  bmPath().addEventListener('keydown', (e) => {
    if (e.key === 'Enter') void bmLoad(bmPath().value)
  })
  $('bm-newdir').addEventListener('click', () => bmNewDir())
  $('bm-cancel').addEventListener('click', () => {
    $('browse-modal').hidden = true
  })
  /** 从原模型目录猜模型名：跳过 mod/tex/00 这类容器段 */
  function guessModelName(parts: string[]): string {
    const skip = /^(mod|tex|mot|motions|00|01|02|03|\d+)$/i
    let cand = ''
    for (let i = parts.length - 1; i >= 0; i--) {
      const p = parts[i]
      if (skip.test(p)) continue
      if (/^[a-z]{1,4}\d{2,3}_\d{2,3}$/i.test(p)) return p
      if (!cand) cand = p
    }
    return cand || 'model'
  }

  $('bm-pick').addEventListener('click', () => {
    if (!bmDir) return
    $('browse-modal').hidden = true
    if (bmMode === 'library') {
      void openLibraryFolder(bmDir)
      return
    }
    if (bmMode === 'cv-out') {
      void fillOutPath()
      return
    }
    inputEl('cv-dir').value = bmDir
    void cv.detect()
  })

  /** 输出框要的是完整 glb 路径：目录 + 模型名。名字优先用「检测」读到的，
   *  没有就现场检测一次，再不行才从路径段猜（.../em101/00/mod → em101）。 */
  let outputPickVersion = 0
  async function fillOutPath(): Promise<void> {
    const version = ++outputPickVersion
    const outputDir = bmDir
    const srcDir = inputEl('cv-dir').value.trim()
    const before = inputEl('cv-out').value
    let name = manualOutputName || (detectedModel?.dir === srcDir ? detectedModel.name : '')
    if (!name && srcDir) {
      try {
        const r = await detectModelFolder(srcDir)
        if (r.ok && r.name) name = r.name
      } catch {
        /* 检测失败就退回路径推测 */
      }
    }
    if (version !== outputPickVersion || inputEl('cv-out').value !== before || inputEl('cv-dir').value.trim() !== srcDir) return
    if (!name) name = guessModelName(srcDir.split(/[\\/]/).filter(Boolean))
    const base = /\.glb$/i.test(name) ? name : `${name}.glb`
    inputEl('cv-out').value = libraryPath(outputDir, base)
  }
  $('browse-modal').addEventListener('click', (e) => {
    if (e.target === $('browse-modal')) $('browse-modal').hidden = true
  })

  $('btn-cv-browse').addEventListener('click', () => void cv.browse())
  $('btn-cv-out-browse').addEventListener('click', () => {
    if (!serverOk) {
      setStatus('目录浏览需要本地服务（python tools/motion_studio.py）')
      return
    }
    // 从当前输出路径（或模型目录）起跳
    const cur = inputEl('cv-out').value.trim()
    const start = cur ? cur.replace(/[\\/][^\\/]*$/, '') : inputEl('cv-dir').value.trim()
    void bmOpen(start, 'cv-out')
  })
  $('btn-cv-detect').addEventListener('click', () => void cv.detect())
  $('btn-cv-preview-src').addEventListener('click', () => void cv.previewSource())

  /** 转换选项恢复默认：直接用 HTML 里的初始值（defaultValue / defaultChecked /
   *  defaultSelected），不在 JS 里另写一份常量 —— 两处各写一份迟早对不上。 */
  const resetConvertOptions = (): void => {
    for (const id of ['cv-tex', 'cv-normal', 'cv-rmt', 'cv-blend', 'cv-smin', 'cv-smooth']) {
      const el = inputEl(id)
      el.value = el.defaultValue
      showSliderValue(id)
    }
    const sel = document.getElementById('cv-interp') as HTMLSelectElement | null
    if (sel) {
      const def = Array.from(sel.options).find((o) => o.defaultSelected)?.value
      if (def) sel.value = def
    }
    for (const id of ['cv-ext', 'cv-scale']) {
      const cb = inputEl(id)
      cb.checked = cb.defaultChecked
    }
  }
  $('btn-cv-reset').addEventListener('click', () => {
    resetConvertOptions()
    setStatus('转换选项已恢复默认')
  })

  // 实时参数：滑块只是改已加载模型的材质，不发请求、不重转
  for (const id of ['lv-blend', 'lv-normal', 'lv-metal', 'lv-rough', 'lv-trans']) {
    inputEl(id).addEventListener('input', () => {
      const lab = document.getElementById(`${id}-v`)
      if (lab) lab.textContent = Number(inputEl(id).value).toFixed(2)
      applyLive()
    })
  }
  inputEl('lv-smooth').addEventListener('input', () => {
    const v = Number(inputEl('lv-smooth').value)
    const lab = document.getElementById('lv-smooth-v')
    if (lab) lab.textContent = v <= 0 ? '关' : `${v}ms`
    // σ 变了 → clip 缓存作废，按新 σ 重算并重播当前动作
    smoothedClips.clear()
    if (currentKey) playClip(currentKey)
  })
  inputEl('lv-double').addEventListener('change', () => applyLive())
  inputEl('lv-fur-shells').addEventListener('change', () => applyLive())
  inputEl('lv-fur-edge').addEventListener('input', () => {
    furEdge.value = Number(inputEl('lv-fur-edge').value)
    setSlider('lv-fur-edge', furEdge.value)
  })
  $('lv-blink').addEventListener('click', () => blinkPreview())
  // 切换配对部件和独立损伤层，保留其余细节。
  $('lv-break').addEventListener('click', () => {
    toggleBreak()
    setStatus(`破坏部位：${BREAK_LABELS[breakLevel]}`)
  })
  $('live-reset').addEventListener('click', () => {
    // matSnaps 里存的是**加载时**的快照，直接用它们重设滑块 + 应用回去。
    // 别在这里重新 collectMatSnaps()：那时材质已被改过，快照就变成了改后的值。
    initLive()
    applyPartVisibility()
    renderPartPanel()
    setStatus('已恢复为模型自带参数（= 转换时读到的游戏配置）')
  })
  ;($('cv-lmt') as HTMLSelectElement).addEventListener('change', (e) => {
    void cv.loadMotions((e.target as HTMLSelectElement).value)
  })
  $('btn-cv-all').addEventListener('click', () => cv.setAllPicked(true))
  $('btn-cv-none').addEventListener('click', () => cv.setAllPicked(false))
  $('btn-cv-dups').addEventListener('click', () => cv.toggleDups())
  inputEl('cv-dir').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') void cv.detect()
  })

  $('btn-cv-convert').addEventListener('click', () => {
    void (async () => {
      const dir = inputEl('cv-dir').value.trim()
      if (!dir) return cv.setDetect(false, '请先填原模型文件夹')
      const selection = beginModelSelection()
      cv.setLog('正在转换（原尺寸贴图较慢，约 30~120 秒；别关窗口）…')
      cv.setDetect(true, '转换中…')
      try {
        const out = inputEl('cv-out').value.trim()
        await grantPath(dir, 'read-dir')
        await grantPath(out, 'write-file')
        const res = await studioRequest('api/convert', {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({
            dir,
            out,
            animSpecs: cv.pickedSpecs(),
            ...cvOpts(),
          }),
        })
        const r = await res.json()
        cv.setLog(r.log || '')
        if (r.ok) {
          cv.setDetect(true, `完成 → ${r.out}`)
          lastConvert = { ...lastConvert, name: r.name, out: r.out }
          previewPath = r.out
          $('btn-cv-open-out').hidden = false
          $('btn-cv-load').hidden = false
          if (selection !== modelSelection) return
          setStatus('转换完成，正在预览新产物…')
          // 自动预览刚转出来的文件：工坊的默认输出是 测试用模型/<mod3名>/<mod3名>.glb，
          // 和项目里手放的 em124.glb 不是同一个路径 —— 不自动跳过去，用户会以为「转换没变化」
          void previewGlb(r.out, false, selection)
        } else {
          cv.setDetect(false, r.error || '转换失败（见日志）')
        }
      } catch (e) {
        cv.setLog(String(e))
        cv.setDetect(false, '转换请求失败')
      }
    })()
  })

  $('btn-cv-export').addEventListener('click', () => {
    void (async () => {
      const dir = inputEl('cv-dir').value.trim()
      if (!dir) return cv.setDetect(false, '请先填原模型文件夹')
      cv.setLog('正在导出动作库（会遍历 mot/ 下所有 .lmt，可能 1~2 分钟）…')
      cv.setDetect(true, '导出动作库中…')
      try {
        await grantPath(dir, 'read-dir')
        const res = await studioRequest('api/export-motions', {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ dir }),
        })
        const r = await res.json()
        cv.setLog(r.log || '')
        if (r.ok) {
          cv.setDetect(true, `动作库 → ${r.motionDir}`)
          lastConvert = { ...lastConvert, motionDir: r.motionDir }
          $('btn-cv-load').hidden = false
          $('btn-cv-open-out').hidden = false
        } else {
          cv.setDetect(false, r.error || '导出失败（见日志）')
        }
      } catch (e) {
        cv.setLog(String(e))
        cv.setDetect(false, '导出请求失败')
      }
    })()
  })

  $('btn-cv-load').addEventListener('click', () => {
    const lc = lastConvert
    const dir = lc.motionDir
      || (lc.out ? lc.out.replace(/[\\/][^\\/]+$/, '') + '/motions' : '')
    const model = lc.out ? lc.out.split(/[\\/]/).pop() ?? '' : ''
    if (!dir) {
      setStatus('还没有可载入的动作库，请先转换并导出动作库')
      return
    }
    libraryDir = dir
    libraryModel = model
    void loadLibrary(dir, model)
  })

  $('btn-cv-open-out').addEventListener('click', () => {
    void (async () => {
      const lc = lastConvert
      const dir = lc.out ? lc.out.replace(/[\\/][^\\/]+$/, '') : ''
      if (!dir) return
      if (serverOk) {
        try {
          await grantPath(dir, 'read-dir')
          const res = requiresSession
            ? await studioRequest('api/open', {
              method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ path: dir }),
            })
            : await studioRequest(`api/open?path=${encodeURIComponent(dir)}`)
          if (res.ok) return
          await checkSaveResponse(res)
        } catch (e) {
          return setStatus(`打开目录失败：${e instanceof Error ? e.message : String(e)}`)
        }
      }
      setStatus('打开目录失败（需要本地服务或桌面程序）')
    })()
  })

  // 重新取景：按当前选中动作采样骨骼位置
  const fit = (): void => {
    const clip = currentKey ? clips.get(currentKey) : null
    frameModel(clip)
  }
  $('btn-fit').addEventListener('click', fit)
  window.addEventListener('keydown', (e) => {
    if (e.ctrlKey && (e.key === 'f' || e.key === 'F')) {
      e.preventDefault()
      fit()
    }
  })

  const btnPlay = $('btn-play') as HTMLButtonElement
  btnPlay.addEventListener('click', () => {
    if (!mixer) return
    if (currentAction) {
      const running = currentAction.isRunning() && currentAction.paused === false
      currentAction.paused = running
      btnPlay.textContent = running ? '播放' : '暂停'
    }
  })
  const btnLoop = $('btn-loop') as HTMLButtonElement
  btnLoop.addEventListener('click', () => {
    loopOn = !loopOn
    btnLoop.textContent = `循环:${loopOn ? '开' : '关'}`
    if (currentAction) {
      configureClipLoop(currentAction, loopOn)
      currentAction.paused = false
      btnPlay.textContent = '暂停'
    }
  })
  const speed = $('speed') as HTMLInputElement
  speed.addEventListener('input', () => {
    const v = Number(speed.value) || 1
    $('speed-label').textContent = `${v.toFixed(2)}x`
    if (mixer) mixer.timeScale = v
  })

  const rename = $('rename') as HTMLInputElement
  rename.addEventListener('input', () => {
    if (!selectedKey) return
    editName(selectedKey, rename.value.trim() || null)
    renderList()
  })
  ;$('btn-clear-name').addEventListener('click', () => {
    if (!selectedKey) return
    rename.value = ''
    editName(selectedKey, null)
    renderList()
  })
  $('btn-retry-names').addEventListener('click', () => void saveNames(true))

  window.addEventListener('keydown', (e) => {
    if (e.target === rename) return
    if (roamEnabled) return
    if (e.code === 'Space') {
      e.preventDefault()
      btnPlay.click()
    }
  })

  setStatus('就绪')
  // 调试：查看某个动作平滑前后的关键帧数（截图/排查用）
  ;(window as unknown as { __studioClip?: (k: string) => unknown }).__studioClip = (k: string) => {
    const raw = clips.get(k)
    const s = smoothedClips.get(playbackCacheKey(k))
    return {
      cacheState: s ? 'cached' : raw ? 'not-cached' : 'missing',
      raw: raw ? { tracks: raw.tracks.length, keys: raw.tracks[0]?.times.length ?? 0 } : null,
      smooth: s ? { tracks: s.tracks.length, keys: s.tracks[0]?.times.length ?? 0 } : null,
    }
  }
  // 调试：弹簧链数量（0 = 模型没带 spn2 参数）
  ;(window as unknown as { __spring?: () => number }).__spring = () => spring?.count ?? 0
  ;(window as unknown as { __springPhys?: () => number }).__springPhys = () => spring?.physicalCount ?? 0

  // ------------------------------------------------------------ 调试/验证接口
  // 都是给无头截图与排查用的：
  // 检查「脚是否真的贴地」需要能量化地读 IK 前后的脚高，光看模型看不出来。
  {
    const w = window as unknown as Record<string, unknown>
    // 直接预览任意 GLB 绝对路径（绕过动作库目录配置）
    w.__studioPreviewGlb = (p: string) => previewGlb(p)
    // 播放某个动作并冻结到指定时间（同帧 A/B / 与游戏真值对拍用）
    //
    // 注意：不能用 action.paused —— three 在 update 里会跳过暂停的 action，
    // 骨骼停在上一姿势（之前 A/B 测出「IK 开关没差别」就是它造成的假象）。
    // 正确做法是把 mixer 的时间缩放置 0（时间不推进），再设 action.time 并
    // 立刻 update(0) 让属性按该时刻写入。
    w.__studioPlay = (key: string, t?: number) => {
      playClip(key)
      if (!currentAction || !mixer) return currentKey
      if (typeof t === 'number') {
        const dur = currentAction.getClip().duration || t
        mixer.timeScale = 0
        currentAction.stopFading()
        currentAction.setEffectiveWeight(1)
        currentAction.paused = false
        currentAction.time = Math.min(Math.max(t, 0), dur)
        mixer.update(0)
        motionAudio?.seek(currentAction.time)
      } else {
        mixer.timeScale = 1
        currentAction.paused = false
      }
      return currentKey
    }
    // 模型/骨架概况：确认骨骼名（L_Foot0 / L_LegL0 / L_LegU0）与 IK 是否初始化成功
    w.__studioModelInfo = () => {
      if (!modelRoot) return { loaded: false }
      const skinned: THREE.SkinnedMesh[] = []
      modelRoot.traverse((o) => {
        if ((o as THREE.SkinnedMesh).isSkinnedMesh) skinned.push(o as THREE.SkinnedMesh)
      })
      const bones = skinned[0]?.skeleton?.bones ?? []
      return {
        loaded: true,
        label: currentModelLabel,
        anims: currentModelAnims.length,
        keys: Array.from(clips.keys()).slice(0, 30),
        currentKey,
        skinned: skinned.map((m) => ({ name: m.name, bones: m.skeleton.bones.length })),
        boneCount: bones.length,
        legBones: bones.map((b) => b.name).filter((n) => /(Foot|Leg|Toe|Hip|Hand|Arm|Palm)/i.test(n)),
        ikEnabled: !!legIK && legIKOn,
        ikChains: legIK ? legIK.ends : null,
        ikContactChains: legIK ? legIK.contactChains : 0,
        ground: !!scene.getObjectByName('ground'),
        groundVisible: !!groundPlane?.visible,
        terrainVisible: !!terrainMesh?.visible,
        gridVisible: !!gridHelper?.visible,
      }
    }
    // 腿部 IK 状态：enabled=false 表示初始化就没成功（animate 里不会解算）
    w.__studioIK = () => {
      if (!legIK) return { enabled: false, reason: 'IK 未启用或没有模型' }
      return legIK.report()
    }
    // 一段时间内的脚高统计（rawY 的范围 = 动画原本的起伏；solvedY 范围 = IK 后残留）
    // 采样 n 帧，每帧至少隔 16ms，返回 min/max/mean。
    w.__studioIKSample = async (frames = 30) => {
      const sampled = legIK
      if (!sampled) return { enabled: false }
      const acc = sampled.chains.map(() => ({ raw: [] as number[], solved: [] as number[] }))
      const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))
      for (let i = 0; i < frames; i++) {
        await sleep(20)
        if (legIK !== sampled) return { enabled: false, reason: '模型已切换' }
        sampled.chains.forEach((c, k) => {
          acc[k]!.raw.push(c.rawY)
          acc[k]!.solved.push(c.solvedY)
        })
      }
      const stat = (a: number[]) => ({
        min: +Math.min(...a).toFixed(4),
        max: +Math.max(...a).toFixed(4),
        mean: +(a.reduce((s, v) => s + v, 0) / a.length).toFixed(4),
      })
      return {
        enabled: true,
        on: legIKOn,
        chains: sampled.chains.map((c, k) => ({
          foot: c.effector.name,
          raw: stat(acc[k]!.raw),
          solved: stat(acc[k]!.solved),
        })),
      }
    }
    // IK 开关（A/B 截图对比）
    w.__studioIKSet = (on: boolean) => {
      legIKOn = !!on
      legIK?.setEnabled(legIKOn)
      return legIKOn
    }
    // Cog 吸髋开关（A4，2026-11-17）：只调 Hip，不参与 IK 循环；默认关闭
    w.__studioIKCog = (on?: boolean) => {
      if (typeof on === 'boolean') legIK?.setCog(on)
      return legIK?.cogEnabled ?? false
    }
    // 脚底贴地闭环（P0-1）开关/速率：返回当前状态，便于自动化脚本与 HUD 对比
    w.__studioIKFootFix = (on?: boolean, rate?: number) => {
      if (typeof on === 'boolean') legIK?.setFootFix(on)
      legIK?.setFootFixParams({ rate })
      return legIK ? { on: legIK.footFix, rate: legIK.footRate, gain: legIK.footGain } : null
    }
    // 脚旋转限幅（P0-2）开关/角度
    w.__studioIKRotLimit = (on?: boolean, deg?: number) => {
      if (typeof on === 'boolean' || typeof deg === 'number') {
        const cur = legIK?.rotLimitEnabled ?? true
        legIK?.setRotLimit(on ?? cur, deg, deg)
      }
      return legIK
        ? { on: legIK.rotLimitEnabled, pitch: legIK.footPitchLimit, roll: legIK.footRollLimit }
        : null
    }
    // 锁旋转轴（P0-3，FootLockRotOption）
    w.__studioIKLockRot = (mode?: string) => {
      if (typeof mode === 'string') legIK?.setLockRotOption(mode)
      return legIK?.lockRotOption ?? 'none'
    }
    // 脚底蒙皮最低点（P0-1 验收真值）：每链 fb 与误差 e（目标 ∈ [-0.02,+0.03]）
    w.__studioFootBottom = () => {
      if (!legIK) return null
      return legIK.chains.map((c) => ({
        foot: c.effector.name,
        footBottomY: c.footBottomY,
        footErr: c.footErr,
        footCorrect: c.footCorrect,
        toeTarget: c.toeTarget,
        grounded: c.grounded,
      }))
    }
    // 钉地开关：true=四脚钉到地面（会压平抬脚）；false=只防穿地
    w.__studioIKGroundLock = (on?: boolean) => {
      if (typeof on === 'boolean') {
        ikGroundLock = on
        legIK?.setGroundLock(ikGroundLock)
        const el = document.getElementById('lv-ik-lock') as HTMLInputElement | null
        if (el) el.checked = on
      }
      return ikGroundLock
    }
    // 脚锁原位开关（待机用）
    w.__studioIKFootLock = (on?: boolean) => {
      if (typeof on === 'boolean') {
        ikFootLock = on
        legIK?.setFootLock(ikFootLock)
        const el = document.getElementById('lv-ik-footlock') as HTMLInputElement | null
        if (el) el.checked = on
      }
      return ikFootLock
    }
    // 实时面板里的勾选框（模型载入时绑定即可，元素一直在）
    {
      const el = document.getElementById('lv-ik-lock') as HTMLInputElement | null
      if (el) {
        el.checked = ikGroundLock
        el.addEventListener('change', () => {
          ikGroundLock = el.checked
          ikUserOverride = true
          legIK?.setGroundLock(ikGroundLock)
        })
      }
      const el2 = document.getElementById('lv-ik-footlock') as HTMLInputElement | null
      if (el2) {
        el2.checked = ikFootLock
        el2.addEventListener('change', () => {
          ikFootLock = el2.checked
          ikUserOverride = true
          legIK?.setFootLock(ikFootLock)
        })
      }
    }
    // 脚部骨骼世界高度：L/R 的 Foot0(踝) / Foot1 / Foot2(趾) 当前世界 Y。
    // 判断「脚底是否真的贴地」看趾骨而不是踝骨 —— 贴地基线是世界 Y=0。
    w.__studioFeet = () => {
      if (!modelRoot) return { loaded: false }
      const v = new THREE.Vector3()
      const out: Record<string, number[]> = {}
      for (const side of ['L', 'R']) {
        for (const n of [0, 1, 2]) {
          const b = modelRoot.getObjectByName(`${side}_Foot${n}`)
          if (b) {
            b.getWorldPosition(v)
            out[`${side}_Foot${n}`] = [+v.x.toFixed(3), +v.y.toFixed(4), +v.z.toFixed(3)]
          }
        }
      }
      return out
    }
    // 任意骨骼/节点的世界坐标（排查用：确认 IK 接触点、脚骨的实际位置）
    w.__studioBone = (name: string) => {
      if (!modelRoot) return { loaded: false }
      const o = modelRoot.getObjectByName(name)
      if (!o) return { found: false }
      const p = o.getWorldPosition(new THREE.Vector3())
      return { found: true, name, pos: [+p.x.toFixed(3), +p.y.toFixed(4), +p.z.toFixed(3)], parent: o.parent?.name ?? null }
    }
    // 骨骼世界朝向（欧拉，度）：排查「模型整体旋转/躯干侧弯」用
    w.__studioBoneRot = (name: string) => {
      if (!modelRoot) return { loaded: false }
      const o = modelRoot.getObjectByName(name)
      if (!o) return { found: false }
      const q = o.getWorldQuaternion(new THREE.Quaternion())
      const e = new THREE.Euler().setFromQuaternion(q, 'YXZ')
      const d = 180 / Math.PI
      return { found: true, euler: [+(e.x * d).toFixed(2), +(e.y * d).toFixed(2), +(e.z * d).toFixed(2)] }
    }
    // 相机取景（截图排查用）：世界坐标
    w.__studioCam = (px: number, py: number, pz: number, tx: number, ty: number, tz: number) => {
      camera.position.set(px, py, pz)
      controls.target.set(tx, ty, tz)
      controls.update()
      return { cam: camera.position.toArray(), target: controls.target.toArray() }
    }
    // 摄像机漫游/相机调试：开关、临时改键、焦距、重置机位（自动化验证用）
    w.__studioRoam = (opts?: {
      enabled?: boolean; keys?: Partial<Record<RoamAction, string>>; step?: number
      fov?: number; resetCam?: boolean; resetFov?: boolean
      speed?: number; slowScale?: number; hold?: string[] | null; clearHold?: boolean
    }) => {
      if (opts?.keys) {
        roamKeys = { ...roamKeys, ...opts.keys }
        refreshRoamUi()
      }
      if (typeof opts?.speed === 'number') roamSpeed = Math.max(ROAM_MIN_SPEED, Math.min(ROAM_MAX_SPEED, opts.speed))
      if (typeof opts?.slowScale === 'number') roamSlowScale = Math.max(ROAM_MIN_SLOW_SCALE, Math.min(ROAM_MAX_SLOW_SCALE, opts.slowScale))
      if (opts?.keys || typeof opts?.speed === 'number' || typeof opts?.slowScale === 'number') refreshRoamUi()
      if (typeof opts?.enabled === 'boolean') setRoamEnabled(opts.enabled)
      if (opts?.clearHold) roamPressed.clear()
      if (Array.isArray(opts?.hold)) {
        roamPressed.clear()
        for (const code of opts.hold) roamPressed.add(code)
      }
      if (typeof opts?.step === 'number') updateRoamCamera(opts.step)
      if (typeof opts?.fov === 'number') setCameraFov(opts.fov)
      if (opts?.resetFov) resetCameraFov()
      if (opts?.resetCam) resetCameraPosition()
      const preciseHeld = Array.from(roamPressed).some((c) => roamActionFor(c) === 'precise')
      return {
        enabled: roamEnabled, keys: { ...roamKeys }, pressed: [...roamPressed],
        speed: roamSpeed, slowScale: roamSlowScale,
        effectiveSpeed: roamSpeed * (preciseHeld ? roamSlowScale : 1),
        cam: camera.position.toArray(), target: controls.target.toArray(),
        quaternion: camera.quaternion.toArray(), fov: camera.fov,
        home: { cam: camHome.pos.toArray(), target: camHome.target.toArray() },
      }
    }
    // 蒙皮后网格的最低世界 Y（抽样顶点算）—— 「脚底是否贴地」的权威判据。
    // 骨骼位置不等于皮肤表面：爪尖骨骼可以在地面上，而皮肤已经穿进地面。
    // footRadius > 0 时只统计「水平距离任一脚踝 < footRadius」的顶点，
    // 这样毛皮/尾巴那些远离脚的最低点不会干扰脚底高度。
    w.__studioMinVertexY = (step = 10, footRadius = 0) => {
      if (!modelRoot) return { loaded: false }
      const meshes: THREE.SkinnedMesh[] = []
      modelRoot.traverse((o) => {
        if ((o as THREE.SkinnedMesh).isSkinnedMesh) meshes.push(o as THREE.SkinnedMesh)
      })
      const ankles: THREE.Vector3[] = []
      if (footRadius > 0) {
        for (const n of ['L_Foot0', 'R_Foot0']) {
          const b = modelRoot.getObjectByName(n)
          if (b) ankles.push(b.getWorldPosition(new THREE.Vector3()))
        }
      }
      const v = new THREE.Vector3()
      let min = Infinity
      let minMesh = ''
      let sampled = 0
      for (const m of meshes) {
        if (!m.visible) continue
        const pos = m.geometry.getAttribute('position') as THREE.BufferAttribute | undefined
        if (!pos) continue
        m.updateMatrixWorld(true)
        // 渲染循环外调用时 boneMatrices 可能是上一帧的；显式算一遍保证读到当前姿势
        m.skeleton.update()
        for (let i = 0; i < pos.count; i += Math.max(1, step)) {
          v.fromBufferAttribute(pos, i)
          m.applyBoneTransform(i, v)
          v.applyMatrix4(m.matrixWorld)
          if (footRadius > 0 && ankles.length) {
            const near = ankles.some((a) => {
              const dx = v.x - a.x
              const dz = v.z - a.z
              return dx * dx + dz * dz < footRadius * footRadius
            })
            if (!near) continue
          }
          if (v.y < min) {
            min = v.y
            minMesh = m.name
          }
          sampled++
        }
      }
      return {
        minY: Number.isFinite(min) ? +min.toFixed(4) : null,
        mesh: minMesh,
        sampled,
      }
    }
    // 把「蒙皮后低于地面」的顶点画成红点（可视化穿地）：
    // 比看侧视截图更直接 —— 红色区域就是实实在在埋进 y=0 以下的皮肤。
    // on=false 时清掉。返回低于地面的顶点数和最低点。
    w.__studioUnderGround = (on = true, step = 5, threshold = -0.02) => {
      const old = scene.getObjectByName('dbg_underground')
      if (old) {
        scene.remove(old)
        const pg = old as THREE.Points
        pg.geometry.dispose()
        ;(pg.material as THREE.Material).dispose()
      }
      if (!on || !modelRoot) return { count: 0 }
      const meshes: THREE.SkinnedMesh[] = []
      modelRoot.traverse((o) => {
        if ((o as THREE.SkinnedMesh).isSkinnedMesh) meshes.push(o as THREE.SkinnedMesh)
      })
      const v = new THREE.Vector3()
      const pts: number[] = []
      let minY = Infinity
      for (const m of meshes) {
        if (!m.visible) continue
        const pos = m.geometry.getAttribute('position') as THREE.BufferAttribute | undefined
        if (!pos) continue
        m.updateMatrixWorld(true)
        m.skeleton.update()
        for (let i = 0; i < pos.count; i += Math.max(1, step)) {
          v.fromBufferAttribute(pos, i)
          m.applyBoneTransform(i, v)
          v.applyMatrix4(m.matrixWorld)
          if (v.y < threshold) {
            pts.push(v.x, v.y, v.z)
            if (v.y < minY) minY = v.y
          }
        }
      }
      if (pts.length) {
        const geo = new THREE.BufferGeometry()
        geo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3))
        const mat = new THREE.PointsMaterial({
          color: 0xff3355, size: 0.07, sizeAttenuation: true, depthTest: false,
        })
        const p = new THREE.Points(geo, mat)
        p.name = 'dbg_underground'
        p.renderOrder = 999
        scene.add(p)
      }
      return { count: pts.length / 3, minY: Number.isFinite(minY) ? +minY.toFixed(4) : null }
    }
  }
  // ---------------- 程序设置 / 仓库与更新检查 ----------------
  const settingsModal = document.getElementById('settings-modal')
  const settingsBuild = document.getElementById('settings-build')
  const updateStatus = document.getElementById('update-status')
  const updateReleases = document.getElementById('update-releases')
  const GITHUB_REPO = 'https://github.com/OLYJNO/MH-studio'
  const GITHUB_RELEASES_API = 'https://api.github.com/repos/OLYJNO/MH-studio/releases/latest'
  let currentBuild = ''
  let currentVersion = ''
  let updateCheckToken = 0

  async function refreshSettingsInfo(): Promise<void> {
    if (settingsBuild) settingsBuild.textContent = '读取中…'
    try {
      const status = await studioJson('api/ping', { cache: 'no-store' }) as {
        build?: string; version?: string; runtime?: string
      }
      currentBuild = String(status.build || '未知')
      currentVersion = String(status.version || '')
      if (settingsBuild) settingsBuild.textContent = `${currentBuild}（${status.runtime || '未知'}）`
    } catch {
      if (settingsBuild) settingsBuild.textContent = '无法读取'
    }
  }

  // 顶部更新提示：启动自动检查发现新版本 / 未连接到仓库时弹出，展示一段时间后自动消失
  const updateBanner = document.getElementById('update-banner')
  const updateBannerText = document.getElementById('update-banner-text')
  const updateBannerLink = document.getElementById('update-banner-link') as HTMLAnchorElement | null
  const updateBannerClose = document.getElementById('update-banner-close')
  let updateBannerTimer = 0
  let updateBannerHideTimer = 0
  function hideUpdateBanner(): void {
    window.clearTimeout(updateBannerTimer)
    if (!updateBanner || updateBanner.hidden) return
    updateBanner.classList.add('closing')
    window.clearTimeout(updateBannerHideTimer)
    updateBannerHideTimer = window.setTimeout(() => {
      updateBanner.hidden = true
      updateBanner.classList.remove('closing')
    }, 220)
  }
  function showUpdateBanner(opts: { text: string; link?: string; warn?: boolean; duration?: number }): void {
    if (!updateBanner || !updateBannerText) return
    window.clearTimeout(updateBannerTimer)
    window.clearTimeout(updateBannerHideTimer)
    updateBanner.classList.remove('closing')
    updateBanner.classList.toggle('warn', !!opts.warn)
    updateBannerText.textContent = opts.text
    if (updateBannerLink) {
      if (opts.link) {
        updateBannerLink.href = opts.link
        updateBannerLink.hidden = false
      } else {
        updateBannerLink.hidden = true
      }
    }
    updateBanner.hidden = false
    // 重新触发入场动画
    updateBanner.classList.remove('show')
    void updateBanner.offsetWidth
    updateBanner.classList.add('show')
    updateBannerTimer = window.setTimeout(hideUpdateBanner, opts.duration ?? 12000)
  }
  updateBannerClose?.addEventListener('click', () => hideUpdateBanner())

  function parseVersion(text: string): number[] | null {
    const m = text.match(/(\d+)\.(\d+)\.(\d+)/)
    return m ? m.slice(1, 4).map(Number) : null
  }
  function compareVersion(latest: number[] | null, cur: number[] | null): number {
    if (!latest || !cur) return 0
    for (let i = 0; i < 3; i++) {
      if (latest[i] !== cur[i]) return latest[i] > cur[i] ? 1 : -1
    }
    return 0
  }
  async function checkForUpdates(mode: 'manual' | 'startup'): Promise<void> {
    const token = ++updateCheckToken
    const say = (text: string): void => {
      if (token === updateCheckToken && updateStatus) updateStatus.textContent = text
    }
    if (mode === 'manual') {
      if (updateReleases) updateReleases.replaceChildren()
      say('正在检查 GitHub 发布…')
    }
    if (!currentBuild && !currentVersion) await refreshSettingsInfo()
    if (token !== updateCheckToken) return
    const result = await fetchLatestRelease(GITHUB_RELEASES_API, GITHUB_REPO)
    if (token !== updateCheckToken) return
    if (!result.ok) {
      if (mode === 'manual') {
        say(result.notFound ? result.reason
          : `检查更新失败：${result.reason}（可稍后重试或打开仓库链接）`)
        if (updateReleases) {
          const a = document.createElement('a')
          a.href = GITHUB_REPO + '/releases'
          a.target = '_blank'
          a.rel = 'noopener noreferrer'
          a.textContent = '在 GitHub 查看仓库与发布'
          updateReleases.appendChild(a)
        }
        return
      }
      showUpdateBanner({
        warn: true,
        text: result.notFound
          ? '未连接到仓库或仓库尚未发布 Release，无法检查更新'
          : '未连接到仓库，无法检查更新',
        duration: 10000,
      })
      return
    }
    const cur = parseVersion(currentVersion || currentBuild)
    const latest = parseVersion(result.tag)
    const cmp = compareVersion(latest, cur)
    let verdict = `最新 Release：${result.tag}（当前版本：${currentBuild || '读取中'}）`
    if (cur && latest) {
      verdict = cmp > 0
        ? `发现新版本 ${result.tag}（当前 ${currentBuild}）`
        : cmp === 0
          ? `已是最新版本（${currentBuild}）`
          : `当前版本 ${currentBuild} 高于最新 Release ${result.tag}`
    }
    say(verdict)
    if (updateReleases) {
      const a = document.createElement('a')
      a.href = result.url
      a.target = '_blank'
      a.rel = 'noopener noreferrer'
      a.textContent = `查看 Release：${result.tag}${result.publishedAt ? ' · ' + result.publishedAt.slice(0, 10) : ''}`
      updateReleases.appendChild(a)
    }
    if (mode === 'startup' && cmp > 0) {
      showUpdateBanner({
        text: `发现新版本 ${result.tag}（当前 ${currentBuild || currentVersion || '未知'}）`,
        link: result.url,
        duration: 12000,
      })
    }
  }
  function checkUpdatesOnStartup(): void {
    if (!autoUpdateCheck) return
    // 等首屏渲染稳定后再请求 GitHub，避免和模型/资源加载抢启动时间
    window.setTimeout(() => { void checkForUpdates('startup') }, 900)
  }
  const autoUpdateCheckbox = document.getElementById('auto-update-check') as HTMLInputElement | null
  autoUpdateCheckbox?.addEventListener('change', () => {
    autoUpdateCheck = autoUpdateCheckbox.checked
    try { localStorage.setItem(AUTO_UPDATE_STORAGE, autoUpdateCheck ? '1' : '0') } catch { /* 隐私模式忽略 */ }
    if (!serverOk) return
    void writeStudioConfig({ [AUTO_UPDATE_FIELD]: autoUpdateCheck ? '1' : '0' }).catch((e) => {
      setStatus(`自动更新设置保存失败：${e instanceof Error ? e.message : String(e)}`)
    })
  })

  const roamKeyStatus = document.getElementById('roam-keys-status')
  let roamKeyMsgTimer = 0
  function showRoamKeyStatus(text: string): void {
    if (!roamKeyStatus) return
    roamKeyStatus.textContent = text
    window.clearTimeout(roamKeyMsgTimer)
    if (text) {
      roamKeyMsgTimer = window.setTimeout(() => {
        if (roamKeyStatus) roamKeyStatus.textContent = ''
      }, 2600)
    }
  }
  // 点击绑定项 → 按下新按键捕获；与已有绑定冲突时两者交换，保证每个动作独立
  document.querySelectorAll<HTMLButtonElement>('[data-roam-action]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const action = btn.dataset.roamAction as RoamAction
      if (!ROAM_ACTIONS.includes(action)) return
      roamBindingCapture = action
      refreshRoamUi()
      showRoamKeyStatus('按下要绑定的按键，Esc 取消')
    })
  })
  window.addEventListener('keydown', (e) => {
    if (!roamBindingCapture) return
    e.preventDefault()
    e.stopPropagation()
    if (e.code === 'Escape') {
      roamBindingCapture = null
      refreshRoamUi()
      showRoamKeyStatus('已取消')
      return
    }
    if (!e.code) return
    const action = roamBindingCapture
    const previous = roamKeys[action]
    for (const other of ROAM_ACTIONS) {
      if (other !== action && roamCodeMatches(roamKeys[other], e.code)) roamKeys[other] = previous
    }
    roamKeys[action] = e.code
    roamBindingCapture = null
    refreshRoamUi()
    showRoamKeyStatus(`已绑定：${ROAM_ACTION_LABELS[action]} → ${roamKeyLabel(e.code)}`)
    void persistRoamKeys()
  }, true)
  document.getElementById('btn-roam-reset')?.addEventListener('click', () => {
    roamKeys = { ...ROAM_DEFAULT_KEYS }
    roamBindingCapture = null
    refreshRoamUi()
    showRoamKeyStatus('已恢复默认按键')
    void persistRoamKeys()
  })
  const roamSpeedEl = document.getElementById('roam-speed') as HTMLInputElement | null
  roamSpeedEl?.addEventListener('input', () => {
    const value = Number(roamSpeedEl.value)
    if (!Number.isFinite(value)) return
    roamSpeed = Math.max(ROAM_MIN_SPEED, Math.min(ROAM_MAX_SPEED, value))
    refreshRoamUi()
    schedulePersistRoamSettings()
  })
  const roamSlowScaleEl = document.getElementById('roam-slow-scale') as HTMLInputElement | null
  roamSlowScaleEl?.addEventListener('input', () => {
    const value = Number(roamSlowScaleEl.value)
    if (!Number.isFinite(value)) return
    roamSlowScale = Math.max(ROAM_MIN_SLOW_SCALE, Math.min(ROAM_MAX_SLOW_SCALE, value / 100))
    refreshRoamUi()
    schedulePersistRoamSettings()
  })
  document.getElementById('btn-roam-speed-reset')?.addEventListener('click', () => {
    roamSpeed = ROAM_DEFAULT_SPEED
    roamSlowScale = ROAM_DEFAULT_SLOW_SCALE
    refreshRoamUi()
    showRoamKeyStatus('已恢复默认速度')
    void persistRoamSettings()
  })

  function closeSettings(): void {
    if (roamBindingCapture) {
      roamBindingCapture = null
      refreshRoamUi()
      showRoamKeyStatus('')
    }
    if (settingsModal) settingsModal.hidden = true
  }
  document.getElementById('btn-settings')?.addEventListener('click', () => {
    if (!settingsModal) return
    settingsModal.hidden = false
    if (autoUpdateCheckbox) autoUpdateCheckbox.checked = autoUpdateCheck
    refreshRoamUi()
    void refreshSettingsInfo()
  })
  document.getElementById('btn-settings-close')?.addEventListener('click', closeSettings)
  settingsModal?.addEventListener('click', (e) => {
    if (e.target === settingsModal) closeSettings()
  })
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && settingsModal && !settingsModal.hidden) closeSettings()
  })
  document.getElementById('btn-check-update')?.addEventListener('click', () => {
    void checkForUpdates('manual')
  })
  // 自动化验证入口（无头脚本用）：触发检查 / 展示提示 / 读取状态
  ;(window as unknown as Record<string, unknown>).__studioUpdate = (opts?: {
    check?: 'manual' | 'startup'
    show?: { text: string; link?: string; warn?: boolean; duration?: number }
    hide?: boolean
  }) => {
    if (opts?.check) void checkForUpdates(opts.check)
    if (opts?.show) showUpdateBanner(opts.show)
    if (opts?.hide) hideUpdateBanner()
    return {
      autoUpdate: autoUpdateCheck,
      build: currentBuild,
      version: currentVersion,
      bannerVisible: !!updateBanner && !updateBanner.hidden,
      bannerText: updateBannerText?.textContent || '',
      bannerLink: updateBannerLink && !updateBannerLink.hidden ? updateBannerLink.href : '',
    }
  }
  ;(window as unknown as { __ready?: boolean }).__ready = true
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', bootstrap, { once: true })
} else {
  bootstrap()
}
