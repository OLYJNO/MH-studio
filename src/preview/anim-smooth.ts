import * as THREE from 'three'

/**
 * 把稀疏关键帧的 AnimationClip 重采样成平滑的密集曲线。
 *
 * 为什么需要：LMT 的关键帧间隔被 4bit 帧字段限制（最粗 15 帧 = 0.5 秒），
 * 转成 glTF 后是 LINEAR 插值 —— 关键帧之间是匀速直线 / 匀速 slerp，
 * 速度在关键帧处**突变**，播放起来就是「一顿一顿、关键帧过渡不顺畅」。
 *
 * 做法：Cardinal 样条（tension 0.5 = Catmull-Rom）重采样到固定 fps；
 * 四元数按分量插值后归一化，并保证相邻帧在同一半球（不然会绕远路抽一下）。
 *
 * 只处理「平均间隔 > thresholdFrames 帧」的轨道：本来就密集的轨道（比如
 * walk 有 90 个关键帧）不动它，免得白白变胖。
 */

/** LMT 的原始帧率，用来判断「这个轨道稀不稀疏」 */
const SRC_FPS = 30

export interface SmoothClipOptions {
  /** 输出采样率，默认 60（每帧一个 key） */
  fps?: number
  /** 平均关键帧间隔超过该帧数才重采样，默认 2.5 帧 */
  thresholdFrames?: number
  /** 0 = 退化成线性，0.5 = Catmull-Rom，越大越圆也越容易过冲 */
  tension?: number
  /** 重采样后额外做几遍 3-tap 低通（默认 1）；0 = 不做 */
  smoothingPasses?: number
  /** 连三次样条轨道一起重采样（默认 false：曲线本身已经够顺，重采样只会变胖） */
  includeCubic?: boolean
}

function isGltfCubicSplineTrack(track: THREE.KeyframeTrack): boolean {
  const factory = (track as unknown as {
    createInterpolant?: { isInterpolantFactoryMethodGLTFCubicSpline?: boolean }
  }).createInterpolant
  return factory?.isInterpolantFactoryMethodGLTFCubicSpline === true
}

export function isCubicSplineTrack(track: THREE.KeyframeTrack): boolean {
  return isGltfCubicSplineTrack(track) || track.getInterpolation() === THREE.InterpolateSmooth
}

function isTransformTrack(track: THREE.KeyframeTrack): boolean {
  return track instanceof THREE.VectorKeyframeTrack || track instanceof THREE.QuaternionKeyframeTrack
}

const IDENTITY_QUATERNION = new Float32Array([0, 0, 0, 1])

function dotQuaternion(a: Float32Array, i: number, b: Float32Array, j: number): number {
  return a[i] * b[j] + a[i + 1] * b[j + 1] + a[i + 2] * b[j + 2] + a[i + 3] * b[j + 3]
}

function normalizeQuaternion(
  values: Float32Array, at: number, fallback: Float32Array, fallbackAt: number,
): void {
  const norm = Math.hypot(values[at], values[at + 1], values[at + 2], values[at + 3])
  if (!Number.isFinite(norm) || norm <= 1e-8) {
    values.set(fallback.subarray(fallbackAt, fallbackAt + 4), at)
    return
  }
  for (let c = 0; c < 4; c++) values[at + c] /= norm
}

function alignQuaternion(values: Float32Array, at: number, previous: number, block = at, width = 4): void {
  if (dotQuaternion(values, at, values, previous) < 0) {
    for (let c = 0; c < width; c++) values[block + c] *= -1
  }
}

/** Prepare a copy before interpolation. glTF tangents follow their key's sign. */
function quaternionSource(track: THREE.KeyframeTrack, gltfCubic: boolean): THREE.KeyframeTrack {
  const clone = track.clone()
  const width = gltfCubic ? 12 : 4
  const valueOffset = gltfCubic ? 4 : 0
  const values = clone.values
  for (let k = 0; k < clone.times.length; k++) {
    const block = k * width
    const at = block + valueOffset
    normalizeQuaternion(values, at, k ? values : IDENTITY_QUATERNION, k ? at - width : 0)
    if (k) alignQuaternion(values, at, at - width, block, width)
  }
  return clone
}

/** 单个轨道是否稀疏 */
export function isSparseTrack(
  track: THREE.KeyframeTrack,
  thresholdFrames = 3,
  includeCubic = false,
): boolean {
  // 三次样条轨道（glTF CUBICSPLINE）本身就是曲线，再重采样只会把它拉回折线。
  // ⚠️ 不能用 getInterpolation()：GLTFLoader 用的是**自定义 interpolant**，
  // getInterpolation() 认不出来（源码注释里写明了），只能查工厂函数上的标记。
  if (isCubicSplineTrack(track)) return includeCubic
  const t = track.times
  if (t.length < 3) return false
  const avg = (t[t.length - 1] - t[0]) / (t.length - 1)
  return avg > thresholdFrames / SRC_FPS
}

/**
 * 单调切线（等价于 Blender F-Curve 的 Auto Clamped 手柄）。
 *
 * 关键帧是局部极值（左右斜率异号）→ 切线取 0，曲线不会冲过关键帧；
 * 否则用中心差分斜率，并夹在 3×min(|左斜率|,|右斜率|) 内。
 * 这样既平滑（速度连续）又**不过冲** —— 过冲正是「动作变形」的观感来源。
 */
function clampTangent(
  centerSlope: number,
  slopeLeft: number,
  slopeRight: number,
  interval: number,
  tension: number,
): number {
  if (slopeLeft * slopeRight <= 0) return 0
  const m = centerSlope * interval * tension * 2
  const limit = 3 * Math.min(Math.abs(slopeLeft), Math.abs(slopeRight)) * interval
  return Math.sign(m) * Math.min(Math.abs(m), limit)
}

function resampleTrack(
  track: THREE.KeyframeTrack,
  duration: number,
  fps: number,
  tension: number,
  smoothingPasses: number,
): THREE.KeyframeTrack {
  const times = track.times
  const isQuat = track instanceof THREE.QuaternionKeyframeTrack
  const isCubic = isCubicSplineTrack(track)
  const gltfCubic = isGltfCubicSplineTrack(track)
  const stride = track.getValueSize() / (gltfCubic ? 3 : 1)
  if (isQuat && stride !== 4) return track
  const source = isQuat ? quaternionSource(track, gltfCubic) : track
  const values = source.values
  const count = times.length
  const n = Math.max(2, Math.round(duration * fps) + 1)
  const outT = new Float32Array(n)
  const outV = new Float32Array(n * stride)
  const p = new Float32Array(stride)
  const cubicInterp = isCubic
    ? (source as unknown as {
        createInterpolant: () => { evaluate: (t: number) => ArrayLike<number> }
      }).createInterpolant()
    : null

  let seg = 0
  for (let k = 0; k < n; k++) {
    const t = Math.min(k / fps, duration)
    outT[k] = t
    if (cubicInterp) {
      const v = cubicInterp.evaluate(t) as ArrayLike<number>
      for (let c = 0; c < stride; c++) p[c] = v[c]
    } else {
      while (seg < count - 2 && times[seg + 1] < t) seg++

      const t1 = times[seg]
      const t2 = Math.max(times[seg + 1], t1 + 1e-6)
      const u = Math.min(Math.max((t - t1) / (t2 - t1), 0), 1)
      const i0 = Math.max(seg - 1, 0)
      const i3 = Math.min(seg + 2, count - 1)
      const t0 = times[i0]
      const t3 = times[i3]
      const dt = t2 - t1

      const u2 = u * u
      const u3 = u2 * u
      const h00 = 2 * u3 - 3 * u2 + 1
      const h10 = u3 - 2 * u2 + u
      const h01 = -2 * u3 + 3 * u2
      const h11 = u3 - u2
      for (let c = 0; c < stride; c++) {
        const y0 = values[i0 * stride + c]
        const y1 = values[seg * stride + c]
        const y2 = values[(seg + 1) * stride + c]
        const y3 = values[i3 * stride + c]
        const dLeft1 = (y1 - y0) / Math.max(t1 - t0, 1e-6)
        const dRight1 = (y2 - y1) / dt
        const dRight2 = (y3 - y2) / Math.max(t3 - t2, 1e-6)
        const m1 = clampTangent((y2 - y0) / Math.max(t2 - t0, 1e-6), dLeft1, dRight1, dt, tension)
        const m2 = clampTangent((y3 - y1) / Math.max(t3 - t1, 1e-6), dRight1, dRight2, dt, tension)
        p[c] = h00 * y1 + h10 * m1 + h01 * y2 + h11 * m2
      }
    }

    const at = k * stride
    if (isQuat) {
      normalizeQuaternion(p, 0, k ? outV : values, k ? at - stride : gltfCubic ? 4 : 0)
    }
    outV.set(p, at)
    if (isQuat && k) alignQuaternion(outV, at, at - stride)
  }

  // 3-tap 低通：样条在稀疏关键帧交界处仍可能留一点速度突变，一遍就够抹平
  for (let pass = 0; pass < smoothingPasses; pass++) {
    const src = outV.slice()
    for (let k = 1; k < n - 1; k++) {
      for (let c = 0; c < stride; c++) {
        const a = (k - 1) * stride + c
        const b = k * stride + c
        const d = (k + 1) * stride + c
        outV[b] = 0.25 * src[a] + 0.5 * src[b] + 0.25 * src[d]
      }
    }
    if (isQuat) for (let k = 1; k < n; k++) {
      const at = k * stride
      normalizeQuaternion(outV, at, src, at)
      alignQuaternion(outV, at, at - stride)
    }
  }

  // 用具体的轨道类型重建：three 靠 ValueTypeName 选 slerp 还是线性插值，
  // 退回基类 KeyframeTrack 会让四元数轨道变成逐分量线性插值（更糟）
  if (isQuat) {
    return new THREE.QuaternionKeyframeTrack(track.name, outT, outV)
  }
  return new THREE.VectorKeyframeTrack(track.name, outT, outV)
}

/**
 * 返回一个平滑后的新 clip（不改原 clip）；没有稀疏轨道时原样返回。
 * 结果可以缓存复用，代价约「轨道数 × 时长 × fps」次浮点运算。
 */
export function smoothClip(
  clip: THREE.AnimationClip,
  opts: SmoothClipOptions = {},
): THREE.AnimationClip {
  const fps = opts.fps ?? 60
  // 3 帧：只平滑真正稀疏的轨道（idle 那种 15 帧间隔的）。
  // 像 walk 那种平均 2.4 帧的已经被采样得够密，再套样条只会把动作改形。
  const threshold = opts.thresholdFrames ?? 3
  // 0.35：比标准 Catmull-Rom(0.5) 更接近线性，拐点过冲更小，
  // 代价是曲线没那么圆 —— 但「动作变形」的抱怨比「不够圆」更严重
  const tension = opts.tension ?? 0.35
  // 不再额外做低通：3-tap 会整体削掉动作幅度，看起来像「软掉了」
  const smoothingPasses = opts.smoothingPasses ?? 0
  const duration = clip.duration
  if (!(duration > 0) || !clip.tracks.length) return clip

  let touched = 0
  const tracks = clip.tracks.map((track) => {
    if (!isTransformTrack(track) || !isSparseTrack(track, threshold, opts.includeCubic)) return track
    const sampled = resampleTrack(track, duration, fps, tension, smoothingPasses)
    if (sampled !== track) touched++
    return sampled
  })
  if (!touched) return clip
  return new THREE.AnimationClip(clip.name, duration, tracks, clip.blendMode)
}

/** Filter evenly sampled transform tracks at the workshop's live sigma. */
export function gaussSmoothClip(clip: THREE.AnimationClip, sigmaMs: number): THREE.AnimationClip {
  if (!(sigmaMs > 0)) return clip
  const tracks = clip.tracks.map((track) => {
    if (!isTransformTrack(track) || isCubicSplineTrack(track)) return track
    const times = track.times
    const count = times.length
    if (count < 5) return track
    const dt = times[1] - times[0]
    if (!(dt > 0)) return track
    for (let i = 1; i < count - 1; i++) {
      if (Math.abs(times[i + 1] - times[i] - dt) > 1e-4) return track
    }

    const sigma = Math.max(0.4, (sigmaMs * 1e-3) / dt)
    const radius = Math.min(Math.round(sigma * 3), Math.floor((count - 1) / 4))
    const kernel: number[] = []
    let sum = 0
    for (let i = -radius; i <= radius; i++) {
      const weight = Math.exp(-0.5 * (i / sigma) ** 2)
      kernel.push(weight)
      sum += weight
    }
    for (let i = 0; i < kernel.length; i++) kernel[i] /= sum

    const isQuat = track instanceof THREE.QuaternionKeyframeTrack
    const size = track.getValueSize()
    if (isQuat && size !== 4) return track
    const input = isQuat ? quaternionSource(track, false).values : track.values
    const loop = isQuat && Math.abs(dotQuaternion(input, 0, input, (count - 1) * size)) > 0.9994
    const output = new Float32Array(input.length)
    const filtered = new Float64Array(size)
    const samples = loop ? count - 1 : count
    for (let i = 0; i < samples; i++) {
      const at = i * size
      filtered.fill(0)
      for (let j = 0; j < kernel.length; j++) {
        const sample = i + j - radius
        const index = loop ? ((sample % samples) + samples) % samples : Math.min(Math.max(sample, 0), count - 1)
        const from = index * size
        const sign = isQuat && dotQuaternion(input, at, input, from) < 0 ? -1 : 1
        const weight = sign * kernel[j]
        for (let c = 0; c < size; c++) filtered[c] += input[from + c] * weight
      }
      output.set(filtered, at)
      if (isQuat) {
        normalizeQuaternion(output, at, input, at)
        if (i) alignQuaternion(output, at, at - size)
      }
    }
    if (loop) {
      const last = (count - 1) * size
      output.set(output.subarray(0, size), last)
      alignQuaternion(output, last, last - size)
    }
    return isQuat ? new THREE.QuaternionKeyframeTrack(track.name, times, output)
      : new THREE.VectorKeyframeTrack(track.name, times, output)
  })
  if (tracks.every((track, index) => track === clip.tracks[index])) return clip
  return new THREE.AnimationClip(clip.name, clip.duration, tracks, clip.blendMode)
}
