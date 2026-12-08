import { useEffect, useRef, useState } from 'react'

import { api } from '../lib/api'
import { loadSharedBlob } from '../lib/sharedImage'

/**
 * Ảnh nằm sau API cần đăng nhập (vd ảnh chốt khay, ảnh xem trước camera). Thẻ <img>
 * không tự gửi token, nên tải bằng fetch có Authorization rồi hiện qua object URL.
 * Đường dẫn ngoài API (http://…) thì hiện thẳng như cũ.
 *
 * `version` đổi (vd updated_at của kết quả khay, hoặc nhịp làm mới) -> tải lại.
 * `keepPrevious`: giữ ảnh cũ cho tới khi ảnh mới về (ảnh làm mới liên tục không nháy trắng);
 * tải lỗi thì vẫn để ảnh cũ, làm mờ đi và ghi chú bên dưới.
 * `onSettled`: gọi khi một lần tải xong (được hoặc lỗi) — để người gọi hẹn lần tải sau,
 * không gửi lần mới khi lần trước còn đang chờ.
 * `timeoutMs`: chờ quá ngần này thì huỷ và coi như lỗi (vẫn gọi onSettled), để mạng treo
 * không làm vòng làm mới đứng hẳn. Lần tải bị thay bằng lần mới / rời trang thì huỷ luôn request.
 * `shared`: dùng chung một lần tải với chỗ khác cần cùng ảnh + version (lib/sharedImage), vd ảnh chốt khay.
 */
export function AuthImage({
  src,
  alt,
  version,
  keepPrevious = false,
  onSettled,
  timeoutMs,
  shared = false,
}: {
  src: string
  alt: string
  version?: string
  keepPrevious?: boolean
  onSettled?: () => void
  timeoutMs?: number
  shared?: boolean
}) {
  const protectedPath = src.startsWith('/api/')
  const [url, setUrl] = useState<string | null>(protectedPath ? null : src)
  const [error, setError] = useState<string | null>(null)
  const current = useRef<string | null>(null)
  const settled = useRef(onSettled)
  settled.current = onSettled

  useEffect(() => {
    if (!protectedPath) {
      setUrl(src)
      return
    }
    let cancelled = false
    let timedOut = false
    const controller = new AbortController()
    const watchdog = timeoutMs
      ? window.setTimeout(() => { timedOut = true; controller.abort() }, timeoutMs)
      : undefined
    if (!keepPrevious) {
      setUrl(null)
      setError(null)
    }
    const load = shared ? loadSharedBlob(src, version) : api.getProtectedFile(src, controller.signal)
    load
      .then((blob) => {
        if (cancelled) return
        const next = URL.createObjectURL(blob)
        const previous = current.current
        current.current = next
        setUrl(next)
        setError(null)
        if (previous) URL.revokeObjectURL(previous)
        settled.current?.()
      })
      .catch((err: Error) => {
        if (cancelled) return
        setError(timedOut ? 'Chờ ảnh quá lâu' : err.message || 'Không tải được ảnh')
        settled.current?.()
      })
      .finally(() => window.clearTimeout(watchdog))
    return () => {
      cancelled = true
      window.clearTimeout(watchdog)
      controller.abort()
    }
  }, [src, protectedPath, version, keepPrevious, timeoutMs, shared])

  // Gỡ object URL cuối cùng khi rời trang.
  useEffect(() => () => {
    if (current.current) URL.revokeObjectURL(current.current)
  }, [])

  if (!url) {
    return error
      ? <div className="tray-image-empty">{error}</div>
      : <div className="tray-image-empty"><span className="spinner sm" /></div>
  }
  return (
    <>
      <img src={url} alt={alt} className={error ? 'image-stale' : undefined} />
      {error && keepPrevious && <span className="hint image-stale-note">Ảnh cũ — {error}</span>}
    </>
  )
}
