/** 工坊由 tools/motion_studio.py 提供的本地服务托管，路径一律用绝对路径 */
export const abs = (p: string): string => '/' + p.replace(/^\/+/, '')

// Preserve raw responses for binary previews, partial conversions and conflicts.
export function studioRequest(path: string, init?: RequestInit): Promise<Response> {
  return fetch(abs(path), init)
}

// Several tools return a useful JSON result even for a non-2xx response.
export async function studioJson<T extends object = Record<string, unknown>>(path: string, init?: RequestInit): Promise<T & Record<string, unknown>> {
  return (await studioRequest(path, init)).json()
}

/** 本地服务是否在跑（决定命名存文件还是 localStorage） */
export let serverOk = false
export let serverLocked = false
export let requiresSession = false

export type LegacyConversion = 'ctcInspect' | 'ctcBake' | 'riseGeometry' | 'riseAnimation' | 'risePhysics'
export interface StudioStatus {
  ok?: boolean
  sessionRequired?: boolean
  authenticated?: boolean
  runtime?: 'source' | 'packaged'
  capabilities?: Partial<Record<LegacyConversion, boolean>>
}

export async function checkSaveResponse(res: Response): Promise<void> {
  const data = await res.json().catch(() => null)
  if (!res.ok || data?.ok !== true) throw new Error(data?.error || `HTTP ${res.status}`)
}

export async function probeSession(): Promise<StudioStatus | null> {
  const token = new URLSearchParams(location.hash.slice(1)).get('studio-session')
  if (token) history.replaceState(null, '', location.pathname + location.search)
  let status: StudioStatus | null = null
  try {
    if (token) {
      const exchange = await studioRequest('api/session', {
        method: 'POST',
        headers: { 'Authorization': `Bearer ${token}`, 'Content-Type': 'application/json' },
        body: '{}',
      })
      serverLocked = !exchange.ok
    }
    const res = await studioRequest('api/ping', { cache: 'no-store' })
    status = res.ok ? await res.json() : null
    requiresSession = status?.sessionRequired === true
    serverLocked = requiresSession && status?.authenticated !== true
    serverOk = status?.ok === true && !serverLocked
  } catch {
    serverOk = false
    serverLocked = Boolean(token)
  }
  return status
}

type GrantKind = 'read-file' | 'read-dir' | 'write-file' | 'write-dir'
export async function grantPath(path: string, kind: GrantKind): Promise<void> {
  if (serverLocked) throw new Error('请用工坊启动地址重新建立会话')
  if (!serverOk || !requiresSession || !path) return
  const res = await studioRequest('api/grant', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ path, kind }),
  })
  await checkSaveResponse(res)
}
type ReleaseCheck =
  | { ok: true; tag: string; url: string; publishedAt: string }
  | { ok: false; reason: string; notFound: boolean }
export async function fetchLatestRelease(endpoint: string, repo: string): Promise<ReleaseCheck> {
  const ctrl = new AbortController()
  const abortTimer = window.setTimeout(() => ctrl.abort(), 8000)
  try {
    const res = await fetch(endpoint, {
      cache: 'no-store', headers: { Accept: 'application/vnd.github+json' }, signal: ctrl.signal,
    })
    if (res.status === 404) {
      return { ok: false, notFound: true, reason: '仓库尚未发布 Release，或仓库暂未公开。' }
    }
    if (!res.ok) {
      const extra = res.status === 403 ? '（可能触发 API 频率限制）' : ''
      return { ok: false, notFound: false, reason: `GitHub HTTP ${res.status}${extra}` }
    }
    const release = await res.json() as {
      tag_name?: string; name?: string; html_url?: string; published_at?: string
    }
    const tag = String(release.tag_name || release.name || '').trim() || '（未标注标签）'
    const href = String(release.html_url || '')
    return {
      ok: true, tag,
      url: href.startsWith(repo + '/releases/') ? href : repo + '/releases',
      publishedAt: String(release.published_at || ''),
    }
  } catch (e) {
    const aborted = e instanceof DOMException && e.name === 'AbortError'
    const detail = aborted ? '连接超时' : (e instanceof Error ? e.message : '')
    return { ok: false, notFound: false, reason: detail ? `未连接到仓库（${detail}）` : '未连接到仓库' }
  } finally {
    window.clearTimeout(abortTimer)
  }
}
