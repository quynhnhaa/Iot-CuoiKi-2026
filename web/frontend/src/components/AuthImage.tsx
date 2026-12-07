import { useEffect, useState } from 'react'

import { api } from '../lib/api'

/**
 * Ảnh nằm sau API cần đăng nhập (vd ảnh chốt khay). Thẻ <img> không tự gửi token,
 * nên tải bằng fetch có Authorization rồi hiện qua object URL.
 * Đường dẫn ngoài API (http://…) thì hiện thẳng như cũ.
 * `version` đổi (vd updated_at của kết quả khay) -> tải lại ảnh mới.
 */
export function AuthImage({ src, alt, version }: { src: string; alt: string; version?: string }) {
  const protectedPath = src.startsWith('/api/')
  const [url, setUrl] = useState<string | null>(protectedPath ? null : src)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    if (!protectedPath) {
      setUrl(src)
      return
    }
    let objectUrl: string | null = null
    let cancelled = false
    setFailed(false)
    api.getProtectedFile(src)
      .then((blob) => {
        if (cancelled) return
        objectUrl = URL.createObjectURL(blob)
        setUrl(objectUrl)
      })
      .catch(() => { if (!cancelled) setFailed(true) })
    return () => {
      cancelled = true
      if (objectUrl) URL.revokeObjectURL(objectUrl)
    }
  }, [src, protectedPath, version])

  if (failed) return <div className="tray-image-empty">Không tải được ảnh</div>
  if (!url) return <div className="tray-image-empty"><span className="spinner sm" /></div>
  return <img src={url} alt={alt} />
}
