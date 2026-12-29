import { serverLocked, serverOk, studioRequest } from '../api/studio'

export function createNameStore(onChange: () => void, showNameStatus: (text: string, retry?: boolean) => void) {
  type NameEdit = { value: string | null; expected: string | null | undefined }
  const names: Record<string, string> = Object.create(null)
  let savedNames: Record<string, string> | null = null
  const nameEdits = new Map<string, NameEdit>()
  let namesSaveTimer = 0
  let namesRead: Promise<void> | null = null
  let namesNeedRead = true
  let namesSaving = false

  function parseNames(data: unknown): Record<string, string> {
    if (!data || typeof data !== 'object' || Array.isArray(data) ||
        Object.values(data).some(value => typeof value !== 'string')) throw new Error('命名表格式无效')
    return Object.assign(Object.create(null), data)
  }

  function renderSavedNames(): void {
    for (const key of Object.keys(names)) delete names[key]
    Object.assign(names, savedNames)
    for (const [key, { value }] of nameEdits) {
      if (value === null) delete names[key]
      else names[key] = value
    }
    onChange()
  }

  async function refreshRemoteNames(): Promise<void> {
    if (!namesRead) {
      namesRead = (async () => {
        const res = await studioRequest('api/names', { cache: 'no-store' })
        if (!res.ok) throw new Error(`HTTP ${res.status}`)
        savedNames = parseNames(await res.json())
        namesNeedRead = false
        renderSavedNames()
      })().catch(error => {
        namesNeedRead = true
        throw error
      }).finally(() => { namesRead = null })
    }
    await namesRead
  }

  async function loadNames(): Promise<void> {
    if (!serverOk) {
      try {
        savedNames = parseNames(JSON.parse(localStorage.getItem('motion-names') ?? '{}'))
      } catch {
        savedNames = null
      }
      renderSavedNames()
      return
    }
    if (namesSaving) return
    try {
      await refreshRemoteNames()
      if (!nameEdits.size) showNameStatus('')
    } catch {
      namesNeedRead = true
      showNameStatus('命名尚未同步', true)
    }
  }

  function scheduleNameSave(): void {
    window.clearTimeout(namesSaveTimer)
    namesSaveTimer = window.setTimeout(() => void saveNames(), 400)
  }

  function editName(key: string, value: string | null): void {
    const prior = nameEdits.get(key)
    nameEdits.set(key, { value, expected: prior ? prior.expected : savedNames ? (savedNames[key] ?? null) : undefined })
    if (value === null) delete names[key]
    else names[key] = value
    showNameStatus('有命名待保存')
    scheduleNameSave()
  }

  async function saveNames(retry = false): Promise<void> {
    if (namesSaving || (!nameEdits.size && !retry)) return
    window.clearTimeout(namesSaveTimer)
    namesSaving = true
    let saved = false
    try {
      if (serverLocked) throw new Error('请用工坊启动地址重新建立会话')
      if (!serverOk) {
        const snapshot = parseNames(JSON.parse(localStorage.getItem('motion-names') ?? '{}'))
        for (const [key, { value }] of nameEdits) {
          if (value === null) delete snapshot[key]
          else snapshot[key] = value
        }
        localStorage.setItem('motion-names', JSON.stringify(snapshot))
        savedNames = snapshot
        nameEdits.clear()
        renderSavedNames()
        showNameStatus('命名已存到此浏览器')
        return
      }
      if (namesRead || namesNeedRead || retry) await refreshRemoteNames()
      if (!nameEdits.size) {
        showNameStatus('命名已同步')
        return
      }
      const sent = new Map(nameEdits)
      for (const [key, edit] of sent) {
        if (edit.expected === undefined || retry) edit.expected = savedNames?.[key] ?? null
      }
      const res = await studioRequest('api/names', {
        method: 'PATCH',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          changes: Object.fromEntries(Array.from(sent, ([key, edit]) => [key, edit.value])),
          expected: Object.fromEntries(Array.from(sent, ([key, edit]) => [key, edit.expected])),
        }),
      })
      if (res.status === 409) {
        showNameStatus('命名已被另一窗口修改。重试将保存本窗口的编辑。', true)
        return
      }
      const result = await res.json()
      if (!res.ok || result?.ok !== true) throw new Error(result?.error || `HTTP ${res.status}`)
      savedNames = parseNames(result.names)
      for (const [key, edit] of sent) {
        const queued = nameEdits.get(key)
        if (queued === edit) nameEdits.delete(key)
        else if (queued) queued.expected = edit.value
      }
      renderSavedNames()
      showNameStatus(nameEdits.size ? '有命名待保存' : '命名已保存')
      saved = true
    } catch (e) {
      showNameStatus(`命名未保存：${e instanceof Error ? e.message : String(e)}`, true)
    } finally {
      namesSaving = false
      if (saved && nameEdits.size) scheduleNameSave()
    }
  }

  return { names, loadNames, saveNames, editName }
}
