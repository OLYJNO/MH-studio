/**
 * 毛发顶点地面钳制（P1-#4 毛发穿地，2026-11-19）。
 *
 * 问题：082 待机时「颈部毛」的蒙皮主导骨骼是动画骨 `Neck0`（不是物理链骨），
 * chain2 物理的地面碰撞（chain-physics 的 applyGroundCollision）管不到它——
 * 实测带物理后全模型最低点仍是 **-0.106m**（主导骨 Neck0）。
 * 转 Neck0 会破坏动画（实测转 Head 把下巴压到 -0.34），重烘焙权重风险更大，
 * 所以用**顶点着色器把世界 Y 钳到地面以上**：只影响穿地的那部分顶点，
 * 视觉上是「毛发被地面托住」，不动骨骼/动画。
 *
 * 实现：给毛发网格的材质包一层 onBeforeCompile（链式包装，不覆盖别处注入，
 * 例如 motion.ts 的 applyReLayers），在 `#include <project_vertex>` 之前
 * 把 object-space 的 transformed 抬升，使其世界 Y >= groundY。
 *
 * 前提：模型节点没有 X/Z 轴旋转（模型根只做 Y 轴朝向 + 缩放 + 平移）。
 * 若以后模型根有 X/Z 旋转，需要改成完整逆变换。
 *
 * 前提的运行时校验（#20，2026-11-21）：着色器拿 `modelMatrix[1].xyz` 当世界竖直方向，
 * 一旦网格的世界矩阵含 X/Z 轴旋转，钳制方向会偏且**静默无提示**。所以挂材质前会检查
 * 每个待处理网格的世界朝向（`getWorldQuaternion` 的 +Y 轴与世界 +Y 夹角），
 * 超过 `VERTICAL_TILT_EPS` 就 `console.warn` 一次并照旧挂载（不改变现有行为，只提示）。
 */

import * as THREE from 'three'

interface GroundClampOptions {
  /** 地面世界 Y（默认 0） */
  groundY?: number
  /** 匹配哪些网格（默认毛发类） */
  match?: RegExp
}

const CLAMP_KEY = 'dshGroundClamp'
/**
 * 「modelMatrix[1].xyz 近似世界竖直方向」这个前提的容差（弧度）。
 * 网格世界矩阵的 +Y 轴与世界 +Y 的夹角超过它就说明含 X/Z 轴旋转（俯仰/侧倾），
 * 近似方向不再可靠；≈0.057°，只挡真实旋转、不误报浮点误差。
 */
const VERTICAL_TILT_EPS = 1e-3
const VERTICAL_TILT_EPS_DEG = (VERTICAL_TILT_EPS * 180) / Math.PI

/** 给 root 下匹配的网格材质加地面钳制；返回新安装钳制的材质数 */
export function applyGroundClamp(
  root: THREE.Object3D,
  opts: GroundClampOptions = {},
): number {
  const groundY = Number.isFinite(opts.groundY) ? (opts.groundY as number) : 0
  const match = opts.match ?? /fur|hair|shellfur|beard/i
  const matching = new Set<THREE.Mesh>()
  const otherMaterials = new Set<THREE.Material>()
  const variants = new Map<THREE.Material, THREE.Material>()
  root.traverse(node => {
    const mesh = node as THREE.Mesh
    if (!mesh.isMesh) return
    match.lastIndex = 0
    if (mesh.name && match.test(mesh.name)) {
      matching.add(mesh)
    } else {
      for (const mat of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
        if (mat) otherMaterials.add(mat)
      }
    }
  })
  function materialForClamp(mat: THREE.Material): THREE.Material {
    if (!mat || !otherMaterials.has(mat)) return mat
    let copy = variants.get(mat)
    if (!copy) {
      copy = mat.clone()
      copy.userData = { ...mat.userData }
      copy.onBeforeCompile = mat.onBeforeCompile
      copy.customProgramCacheKey = mat.customProgramCacheKey
      variants.set(mat, copy)
    }
    return copy
  }
  let installed = 0
  /** 前提校验（#20）每个 root 只 warn 一次 */
  let tiltWarned = false
  // 复用：前提校验临时量（每次加载只跑，不在每帧路径上，但没必要反复 new）
  const _q = new THREE.Quaternion()
  const _up = new THREE.Vector3()
  for (const mesh of matching) {
    // 前提校验（#20）：顶点着色器用 modelMatrix[1].xyz（= 网格世界矩阵 +Y 轴）当竖直方向，
    // 只有世界旋转是绕 Y 轴（朝向）时才成立；含 X/Z 旋转时钳制方向会偏且静默无提示。
    // 这里检测到就 warn 一次，**照旧挂载**（近似仍按原逻辑生效，严格解需完整逆变换）。
    if (!tiltWarned) {
      mesh.updateWorldMatrix(true, false)
      mesh.getWorldQuaternion(_q)
      _up.set(0, 1, 0).applyQuaternion(_q)
      const tiltDeg = (Math.acos(Math.min(1, Math.max(-1, _up.y))) * 180) / Math.PI
      if (tiltDeg > VERTICAL_TILT_EPS_DEG) {
        tiltWarned = true
        console.warn(`[ground-clamp] 网格 "${mesh.name}" 的世界矩阵含 X/Z 轴旋转`
          + `（+Y 偏离世界竖直 ${tiltDeg.toFixed(2)}°）：顶点着色器用 modelMatrix[1].xyz `
          + '近似竖直方向，毛发地面钳制方向可能不准；需要走完整逆变换（世界→物体空间）'
          + '才能保证平贴。当前仍按原逻辑挂载（行为不变，仅提示）')
      }
    }
    const applyMaterial = (source: THREE.Material): THREE.Material => {
      const mat = materialForClamp(source)
      if (!mat || mat.userData[CLAMP_KEY]) return mat
      mat.userData[CLAMP_KEY] = true
      const prevCompile = mat.onBeforeCompile
      const prevKey = mat.customProgramCacheKey()
      mat.onBeforeCompile = function (shader, renderer) {
        prevCompile.call(this, shader, renderer)
        injectClamp(shader, groundY)
      }
      mat.customProgramCacheKey = () => `${prevKey}|${CLAMP_KEY}|${groundY}`
      mat.needsUpdate = true
      installed++
      return mat
    }
    if (Array.isArray(mesh.material)) mesh.material = mesh.material.map(applyMaterial)
    else mesh.material = applyMaterial(mesh.material)
  }
  return installed
}

/**
 * 地形参数（与 motion.ts 的程序化地形噪声完全一致）：地形开启时，毛发地面钳制
 * 按世界 XZ 计算地形高度（而不是固定 y=0），即「毛发与地形有碰撞」。
 * 共享对象：注入材质时直接引用，参数变化只改 value 即可全材质生效。
 */
export const groundClampTerrain = {
  /**
   * 毛发地面钳制总开关（2026-11-24 加，**默认 0 = 关闭**）。
   *
   * 游戏自己不做这一步：毛发该垂到地下时就垂，有些动作（该陷地/肢体交叉）
   * 被顶点着色器硬抬会「撑离地面」，看起来更怪。
   * 需要「展示不穿地」时由工坊 UI 勾选打开。
   */
  on: { value: 0 },
  clampOn: { value: 0 },
  amp: { value: 0.4 },
  freq: { value: 0.5 },
  seed: { value: 1 },
}

function injectClamp(shader: unknown, groundY: number): void {
  const sh = shader as {
    uniforms?: Record<string, { value: unknown }>
    vertexShader?: string
  }
  if (!sh || typeof sh.vertexShader !== 'string') return
  sh.uniforms ||= {}
  sh.uniforms.uGroundClampY = { value: groundY }
  sh.uniforms.uTerrainOn = groundClampTerrain.on
  sh.uniforms.uClampOn = groundClampTerrain.clampOn
  sh.uniforms.uTerrainAmp = groundClampTerrain.amp
  sh.uniforms.uTerrainFreq = groundClampTerrain.freq
  sh.uniforms.uTerrainSeed = groundClampTerrain.seed
  if (sh.vertexShader.includes('uTerrainOn')) return
  sh.vertexShader = `uniform float uGroundClampY;
uniform float uTerrainOn;
uniform float uClampOn;
uniform float uTerrainAmp;
uniform float uTerrainFreq;
uniform float uTerrainSeed;
float _dshGroundH(vec2 xz) {
  if (uTerrainOn < 0.5) return uGroundClampY;
  float s = uTerrainSeed;
  float h = (sin(xz.x * 0.25 * uTerrainFreq + s * 1.3) * 0.5
    + sin(xz.y * 0.33 * uTerrainFreq + 1.3 + s * 2.1) * 0.3
    + sin((xz.x + xz.y) * 0.15 * uTerrainFreq + s * 0.7) * 0.2) * uTerrainAmp * 2.0;
  return uGroundClampY + h;
}
` + sh.vertexShader
  sh.vertexShader = sh.vertexShader.replace(
    '#include <project_vertex>',
    `{
  if (uClampOn > 0.5) {
    vec4 _dshWp = modelMatrix * vec4(transformed, 1.0);
    float _dshGh = _dshGroundH(_dshWp.xz);
    if (_dshWp.y < _dshGh) {
      float _dshSy = length(modelMatrix[1].xyz);
      transformed.y += (_dshGh - _dshWp.y) / max(_dshSy, 1e-6);
    }
  }
}
#include <project_vertex>`,
  )
}
