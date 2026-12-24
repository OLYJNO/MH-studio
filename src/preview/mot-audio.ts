/**
 * 动作音效同步（mot MotionEvent → 音频）。
 *
 * 数据来源（两个层次，优先 extras）：
 *   1. glTF `scenes[0].extras.audio`：
 *        { version, fps, base: 'audio/em0082/', clips: { <clip>: [ {frame, frameEnd?, triggerId?, files?} ] },
 *          triggerFiles: { <triggerId>: ['<mediaId>.ogg', ...] } }
 *   2. 没有 extras 时按动画名自动探测（`em0082_00_055_Loop` → `audio/em0082/audio_extras.json`）
 *
 * 播放规则：
 *   - 一次性事件（没有 frameEnd）：时间越过该帧时播一次；循环动画换圈后重新计
 *   - 区间事件（有 frameEnd）：进入 [frame, frameEnd) 起播并 loop，离开区间停
 *   - 同一时刻多个音效：全部播放（游戏里就是这样叠的）
 *   - files 为空（映射表还没填）：静默，不报错
 *
 * 为什么不用 Web Audio 精确调度：预览窗口不是音频工作台，HTMLAudio 的
 * play() 延迟在 10ms 量级，对动作音效足够；Web Audio 还得自己管解码缓存。
 */
import type * as THREE from 'three'

export interface MotAudioEvent {
  /** 关键帧（60fps 帧号） */
  frame: number
  /** 区间事件的结束帧；不填 = 一次性 */
  frameEnd?: number | null
  /** mot 里的 TriggerId（32 位哈希 hex） */
  triggerId?: string
  /** 直接指定音频文件（相对 base）；优先于 triggerFiles */
  files?: string[]
}

export interface MotAudioExtras {
  version?: number
  fps?: number
  base?: string
  volume?: number
  clips?: Record<string, MotAudioEvent[]>
  triggerFiles?: Record<string, string[]>
}

interface LoopVoice {
  kind: 'loop'
  audio: HTMLAudioElement
}

interface PlaybackStep {
  duration: number
  loopDelta: number
}

export class MotAudio {
  private readonly base: string
  private readonly fps: number
  private readonly clips: Record<string, MotAudioEvent[]>
  private readonly triggerFiles: Record<string, string[]>
  private played = new Set<HTMLAudioElement>()
  private loops = new Map<string, LoopVoice>()

  private clipName: string | null = null
  private events: MotAudioEvent[] = []
  private lastTime = -1
  private fired = new Set<number>()
  private warnedAutoplay = false
  private suspended = false
  private disposed = false
  private userVolume = 1

  /** 最近一次播放的日志（调试面板用） */
  readonly recent: string[] = []

  constructor(extras: MotAudioExtras) {
    this.base = extras.base || ''
    this.fps = extras.fps && extras.fps > 0 ? extras.fps : 60
    this.clips = extras.clips || {}
    this.triggerFiles = extras.triggerFiles || {}
    this.userVolume = typeof extras.volume === 'number' ? extras.volume : 1
  }

  static fromExtras(extras: unknown): MotAudio | null {
    if (!extras || typeof extras !== 'object') return null
    const e = extras as MotAudioExtras
    if (!e.clips && !e.triggerFiles) return null
    return new MotAudio(e)
  }

  /** 按动画名前缀（em0082_… → em0082）自动找 <base>/audio_extras.json */
  static async loadForClips(clipNames: string[], base = 'audio/'): Promise<MotAudio | null> {
    const em = detectEm(clipNames)
    if (!em) return null
    const url = `${base}${em}/audio_extras.json`
    try {
      const res = await fetch(url, { cache: 'no-cache' })
      if (!res.ok) return null
      const extras = (await res.json()) as MotAudioExtras
      if (!extras.base) extras.base = `${base}${em}/`
      const audio = new MotAudio(extras)
      console.log(`[mot-audio] 已加载 ${url}：clips=${Object.keys(extras.clips || {}).length}`
        + ` triggerFiles=${Object.keys(extras.triggerFiles || {}).length}`)
      return audio
    } catch (err) {
      console.warn('[mot-audio] 加载失败（忽略）:', url, err)
      return null
    }
  }

  get hasFiles(): boolean {
    return Object.keys(this.triggerFiles).length > 0
  }

  get activeVoiceCount(): number {
    return [...this.played, ...[...this.loops.values()].map(v => v.audio)]
      .filter(a => !a.paused && !a.ended && a.readyState >= 2).length
  }

  get volume(): number {
    return this.userVolume
  }

  set volume(v: number) {
    this.userVolume = Math.min(1, Math.max(0, v))
    for (const a of this.played) a.volume = this.userVolume
    for (const v2 of this.loops.values()) v2.audio.volume = this.userVolume
  }

  /** 自然回待机时允许已开始的一次性声音继续播放。 */
  setClip(name: string | null, { keepOneShots = false } = {}): void {
    if (this.disposed) return
    this.clipName = name
    this.events = (name && this.clips[name]) ? [...this.clips[name]].sort((a, b) => a.frame - b.frame) : []
    this.lastTime = -1
    this.fired.clear()
    if (keepOneShots) this.stopAllLoops()
    else this.stopVoices()
  }

  /** 主动定位后从该时刻继续调度，不补播跳过的事件。 */
  seek(time: number): void {
    if (this.disposed) return
    this.lastTime = Number.isFinite(time) ? time : 0
    this.fired.clear()
    this.markPast(this.lastTime)
    this.stopVoices()
  }

  /** 随动画暂停/恢复声音，保留区间位置。 */
  setPaused(paused: boolean): void {
    if (this.disposed || this.suspended === paused) return
    this.suspended = paused
    const voices = [...this.played, ...[...this.loops.values()].map(v => v.audio)]
    for (const a of voices) {
      if (paused) { try { a.pause() } catch { /* ignore */ } }
      else if (!a.ended) void a.play().catch(err => this.onAutoplayBlocked(err))
    }
  }

  /**
   * 每帧调用。time 为当前 AnimationAction 的秒数。
   * 工坊传入 mixer 的真实回绕次数。旧调用方仍按时间倒退识别换圈。
   */
  update(time: number, step?: PlaybackStep): void {
    if (this.suspended) return
    if (this.disposed || !this.events.length) {
      if (this.loops.size) this.advanceLoops(-1)
      return
    }
    const t = Number.isFinite(time) ? time : 0
    const wrapped = this.lastTime >= 0 && t + 1e-3 < this.lastTime
    let from = this.lastTime
    if (this.lastTime < 0) {
      this.markPast(t)
    } else if (step) {
      if (step.loopDelta === 1 && Number.isFinite(step.duration) && step.duration > 0) {
        this.playCrossedEvents(from, step.duration)
        this.fired.clear()
        from = -1
      } else if (step.loopDelta !== 0 || wrapped) {
        // 跨多圈或非正常倒退只同步落点，避免瞬间补播跳过的区间。
        this.seek(t)
        this.advanceLoops(t)
        return
      }
    } else if (wrapped) {
      this.fired.clear()
      from = -1
    }
    this.playCrossedEvents(from, t)
    this.advanceLoops(t)
    this.lastTime = t
  }

  /** 正向自然结束时结算到末帧，不再启动区间音源。 */
  finish(duration: number, previousTime: number): void {
    if (this.disposed) return
    this.stopAllLoops()
    this.setPaused(false)
    this.playCrossedEvents(this.lastTime < 0 ? previousTime : this.lastTime, duration)
    this.lastTime = duration
  }

  dispose(): void {
    this.disposed = true
    this.stopVoices()
  }

  private markPast(time: number): void {
    for (let i = 0; i < this.events.length; i++) {
      const ev = this.events[i]
      if (ev.frameEnd == null && ev.frame / this.fps <= time) this.fired.add(i)
    }
  }

  private playCrossedEvents(from: number, to: number): void {
    for (let i = 0; i < this.events.length; i++) {
      const ev = this.events[i]
      if (ev.frameEnd != null || this.fired.has(i)) continue
      const sec = ev.frame / this.fps
      if (sec <= to + 1e-4 && sec > from) {
        this.fired.add(i)
        this.playOneShot(ev)
      }
    }
  }

  private advanceLoops(t: number): void {
    const active = new Set<string>()
    for (let i = 0; i < this.events.length; i++) {
      const ev = this.events[i]
      if (ev.frameEnd == null) continue
      const start = ev.frame / this.fps
      const end = (ev.frameEnd as number) / this.fps
      const on = t >= start && t < end
      const key = `${i}`
      if (on) {
        active.add(key)
        if (!this.loops.has(key)) {
          const file = this.pickFile(ev)
          if (file) {
            const a = this.makeAudio(file, true)
            if (a) {
              this.loops.set(key, { kind: 'loop', audio: a })
              void a.play().catch((err) => this.onAutoplayBlocked(err))
            }
          }
        }
      }
    }
    for (const [key, voice] of [...this.loops]) {
      if (!active.has(key)) {
        try { voice.audio.pause() } catch { /* ignore */ }
        this.loops.delete(key)
      }
    }
  }

  private stopAllLoops(): void {
    for (const v of this.loops.values()) {
      try { v.audio.pause() } catch { /* ignore */ }
    }
    this.loops.clear()
  }

  private stopVoices(): void {
    this.stopAllLoops()
    for (const a of this.played) { try { a.pause() } catch { /* ignore */ } }
    this.played.clear()
  }

  private playOneShot(ev: MotAudioEvent): void {
    const file = this.pickFile(ev)
    if (!file) return
    const a = this.makeAudio(file, false)
    if (!a) return
    this.played.add(a)
    a.addEventListener('ended', () => this.played.delete(a), { once: true })
    void a.play().catch((err) => {
      this.played.delete(a)
      this.onAutoplayBlocked(err)
    })
    if (this.recent.length > 40) this.recent.shift()
    this.recent.push(`${this.clipName || '?'} @${ev.frame}f → ${file}`)
  }

  private pickFile(ev: MotAudioEvent): string | null {
    let files = ev.files && ev.files.length ? ev.files : undefined
    if (!files && ev.triggerId) {
      files = this.triggerFiles[ev.triggerId.toLowerCase()]
    }
    if (!files || !files.length) return null
    return files[Math.floor(Math.random() * files.length)]
  }

  private makeAudio(file: string, loop: boolean): HTMLAudioElement | null {
    try {
      const a = new Audio(this.base + file)
      a.preload = 'auto'
      a.volume = this.userVolume
      a.loop = loop
      return a
    } catch {
      return null
    }
  }

  private onAutoplayBlocked(err: unknown): void {
    if (this.warnedAutoplay) return
    this.warnedAutoplay = true
    console.warn('[mot-audio] 播放被浏览器拦截（需要一次用户交互后才能自动播）:', err)
  }
}

/** 从动画名里认怪物 id（em0082_00_055_Loop → em0082） */
export function detectEm(clipNames: readonly string[]): string | null {
  for (const n of clipNames) {
    const m = /^(em\d{4})_/i.exec(n)
    if (m) return m[1].toLowerCase()
  }
  return null
}

/** 从 glTF scene.userData 里取 extras.audio（如果模型里烘过） */
export function audioExtrasOf(root: THREE.Object3D): unknown {
  const data = root.userData as Record<string, unknown> | undefined
  return data?.audio
}
