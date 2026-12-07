import { useState } from 'react'

import { api } from '../lib/api'
import { RoleGate } from '../lib/auth'
import { Icon } from './Icon'

/**
 * Nút "Thử lại" gửi ảnh chốt khay: web nhờ máy đếm lấy ảnh trong bản dự phòng
 * (results/ trên Pi) gửi lại. Dùng khi Pi đã thử 3 lần lúc chạy mà vẫn lỗi.
 * Chỉ người vận hành / admin thấy nút.
 */
export function RetryImageButton({
  batchId,
  tray,
  label = 'Thử lại',
  onDone,
}: {
  batchId: number
  tray: number
  label?: string
  onDone: () => void
}) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function retry() {
    setBusy(true)
    setError(null)
    try {
      await api.retryTrayImage(batchId, tray)
      onDone()
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <RoleGate roles={['admin', 'operator']}>
      <span className="retry-image">
        <button type="button" className="btn secondary sm" disabled={busy} onClick={() => void retry()}>
          {busy ? <span className="spinner sm" aria-hidden /> : <Icon name="download" size={14} />}
          {busy ? 'Đang gửi lại…' : label}
        </button>
        {error && <span className="retry-image-error" role="alert">{error}</span>}
      </span>
    </RoleGate>
  )
}
