import { serverOk } from '../api/studio'
import { readStudioConfig, writeStudioConfig } from './config'

export type BrowseMode = 'cv-dir' | 'cv-out' | 'model' | 'library'

// Empty string means cancel. Only a missing or failed bridge falls back to browsing.
export async function pickNativeFolder(): Promise<string | null> {
  const bridge = (window as Window & { pywebview?: { api?: { pick_folder?: () => Promise<unknown> } } }).pywebview
  try {
    const result = await bridge?.api?.pick_folder?.()
    if (typeof result === 'string') return result
    if (result && typeof result === 'object' && 'error' in result) {
      console.warn('[studio] pick_folder failed:', result.error)
    }
  } catch {
    return null
  }
  return null
}

export function createFolderHistory(setStatus: (text: string) => void) {
  /** 记住每种选择器上次打开的目录，省得每次都从默认位置翻 */
  const lastDirKey = (mode: BrowseMode): string => `motion-lastdir:${mode}`
  /** 优先读后端 config（exe 里 localStorage 不持久），退回 localStorage */
  const getLastDir = async (mode: BrowseMode): Promise<string> => {
    try {
      if (serverOk) {
        const cfg = await readStudioConfig()
        const v = cfg?.[lastDirKey(mode)]
        if (typeof v === 'string' && v) return v
      }
    } catch {
      /* 忽略 */
    }
    try {
      return localStorage.getItem(lastDirKey(mode)) ?? ''
    } catch {
      return ''
    }
  }
  /** 提交当前选择器的目录，同时写 localStorage 兜底 */
  const setLastDir = (mode: BrowseMode, dir: string): void => {
    if (!dir) return
    try {
      localStorage.setItem(lastDirKey(mode), dir)
    } catch {
      /* 隐私模式忽略 */
    }
    if (!serverOk) return
    void writeStudioConfig({ [lastDirKey(mode)]: dir }).catch(e => {
      setStatus(`选择器目录未保存：${e instanceof Error ? e.message : String(e)}`)
    })
  }

  return { getLastDir, setLastDir }
}
