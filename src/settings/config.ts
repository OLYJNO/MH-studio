import { checkSaveResponse, serverLocked, serverOk, studioRequest } from '../api/studio'

const configKey = 'motion-studio-config'

function readLocalConfig(): Record<string, unknown> {
  const raw = localStorage.getItem(configKey)
  const data = raw === null ? {} : JSON.parse(raw)
  if (!data || typeof data !== 'object' || Array.isArray(data)) throw new Error('本地设置格式无效')
  return data
}

export async function readStudioConfig(): Promise<Record<string, unknown> | null> {
  if (serverLocked) return null
  if (!serverOk) {
    try {
      return localStorage.getItem(configKey) === null ? null : readLocalConfig()
    } catch {
      return null
    }
  }
  try {
    const res = await studioRequest('api/config', { cache: 'no-store' })
    const raw = res.ok ? await res.text() : ''
    return raw ? JSON.parse(raw) : null
  } catch {
    return null
  }
}

export async function writeStudioConfig(cfg: Record<string, string>): Promise<void> {
  if (serverLocked) throw new Error('请用工坊启动地址重新建立会话')
  if (!serverOk) {
    // Keep read and merge synchronous so overlapping saves in this window preserve both edits.
    localStorage.setItem(configKey, JSON.stringify({ ...readLocalConfig(), ...cfg }))
    return
  }
  const res = await studioRequest('api/config', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(cfg),
  })
  await checkSaveResponse(res)
}
