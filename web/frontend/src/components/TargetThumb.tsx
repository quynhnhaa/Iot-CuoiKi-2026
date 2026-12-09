import { useState } from 'react'

import { api, type Target, type TargetImage } from '../lib/api'
import { useToast } from '../lib/toast'
import { AuthImage } from './AuthImage'
import { ImageViewerDialog } from './ImageViewerDialog'

/**
 * Ảnh đại diện của một loại thuốc (ảnh thu nhỏ của ảnh đầu tiên) kèm số ảnh.
 * Bấm vào thì tải danh sách ảnh đầy đủ rồi mở ảnh lớn, chuyển qua lại các ảnh.
 * Dùng ở bảng mẫu chuẩn và popup chọn thuốc khi train.
 */
export function TargetThumb({ target, disabled = false }: { target: Target; disabled?: boolean }) {
  const toast = useToast()
  const [opening, setOpening] = useState(false)
  const [images, setImages] = useState<TargetImage[] | null>(null)

  // `!= null`: danh sách tải từ backend cũ không có cover_image_id (undefined) thì không gọi ảnh.
  if (target.image_count === 0 || target.cover_image_id == null) {
    return <span className="thumb-empty">Chưa có ảnh</span>
  }
  const coverId = target.cover_image_id

  async function open() {
    if (opening || disabled) return
    setOpening(true)
    try {
      const list = await api.listTargetImages(target.id)
      if (list.length > 0) setImages(list)
      else toast.error(`Mẫu ${target.code} chưa có ảnh nào.`)
    } catch (err) {
      toast.error(`Không tải được ảnh của ${target.code}: ${(err as Error).message}`)
    } finally {
      setOpening(false)
    }
  }

  return (
    <>
      <button type="button" className="thumb-button" disabled={disabled}
        aria-label={`Xem ảnh mẫu ${target.code} (${target.image_count} ảnh)`}
        aria-busy={opening}
        onClick={() => void open()}>
        <AuthImage src={api.targetThumbPath(target.id, coverId)} alt={`Ảnh mẫu ${target.code}`} />
        <span className="thumb-more">{target.image_count} ảnh</span>
        {opening && <span className="thumb-loading"><span className="spinner sm" /></span>}
      </button>
      {images && (
        <ImageViewerDialog
          targetId={target.id}
          title={`${target.code} · ${target.name}`}
          images={images}
          startIndex={0}
          onClose={() => setImages(null)}
        />
      )}
    </>
  )
}
