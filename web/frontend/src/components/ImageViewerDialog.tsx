import { useEffect, useRef, useState } from 'react'

import { api, type TargetImage } from '../lib/api'
import { AuthImage } from './AuthImage'

/**
 * Xem ảnh mẫu cỡ lớn, chuyển qua lại các ảnh của cùng loại thuốc (nút hoặc phím ←/→).
 * Là một dialog riêng chồng lên popup đang mở: Esc / bấm nền / Đóng chỉ tắt ảnh này.
 */
export function ImageViewerDialog({
  targetId,
  title,
  images,
  startIndex,
  onClose,
}: {
  targetId: number
  title: string
  images: TargetImage[]
  startIndex: number
  onClose: () => void
}) {
  const ref = useRef<HTMLDialogElement | null>(null)
  const [index, setIndex] = useState(() => Math.min(Math.max(startIndex, 0), images.length - 1))
  useEffect(() => { ref.current?.showModal() }, [])

  const count = images.length
  const image = images[index]
  const go = (step: number) => setIndex((current) => (current + step + count) % count)

  return (
    <dialog
      ref={ref}
      className="log-dialog image-viewer"
      aria-label={`Ảnh mẫu ${title}`}
      onClose={(event) => { if (event.target === event.currentTarget) onClose() }}
      onClick={(event) => { if (event.target === ref.current) ref.current?.close() }}
      onKeyDown={(event) => {
        if (count < 2) return
        if (event.key === 'ArrowLeft') { event.preventDefault(); go(-1) }
        if (event.key === 'ArrowRight') { event.preventDefault(); go(1) }
      }}
    >
      <div className="log-dialog-head">
        <div>
          <div className="log-dialog-title">{title}</div>
          <div className="hint">Ảnh {index + 1}/{count} · {image.original_name}</div>
        </div>
        <button type="button" className="btn secondary sm" onClick={() => ref.current?.close()}>Đóng</button>
      </div>
      <div className="image-viewer-body">
        {count > 1 && (
          <button type="button" className="btn secondary image-viewer-nav" aria-label="Ảnh trước" onClick={() => go(-1)}>‹</button>
        )}
        <div className="image-viewer-frame">
          <AuthImage key={image.id} src={api.targetImagePath(targetId, image.id)} alt={`${title} — ảnh ${index + 1}`} />
        </div>
        {count > 1 && (
          <button type="button" className="btn secondary image-viewer-nav" aria-label="Ảnh sau" onClick={() => go(1)}>›</button>
        )}
      </div>
    </dialog>
  )
}
