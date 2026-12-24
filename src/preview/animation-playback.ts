import { LoopOnce, LoopRepeat, type AnimationAction, type AnimationMixer } from 'three'

export const LEGACY_SPRING_STARTUP_STEP = 1 / 60

/** 采样旧 spring 的首个参考姿态，返回当前帧余下可用于物理的时间。 */
export function advanceLegacySpringStartup(
  mixer: AnimationMixer,
  startup: { remaining: number },
  dt: number,
  capture: () => void,
): number {
  const untilSample = startup.remaining
  startup.remaining = Math.max(0, untilSample - dt)
  if (dt <= untilSample) {
    mixer.update(dt)
    // 调用方在恰好命中采样时照常初始化物理，保持原有 60 Hz 顺序。
    return startup.remaining > 0 ? 0 : dt
  }
  // 直接求值到参考时刻，淡入期间两端姿态插值不能还原中间的混合结果。
  mixer.update(untilSample)
  capture()
  const remainder = dt - untilSample
  mixer.update(remainder)
  return remainder
}

/** 零时长动作是静态姿势，不能用 LoopRepeat（three.js 会除以零）。 */
export function configureClipLoop(action: AnimationAction, loop: boolean): void {
  const staticPose = !(action.getClip().duration > 0)
  action.loop = loop && !staticPose ? LoopRepeat : LoopOnce
  action.clampWhenFinished = staticPose || !loop
}
