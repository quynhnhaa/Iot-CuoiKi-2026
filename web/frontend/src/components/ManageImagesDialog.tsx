import { useEffect, useRef, useState } from 'react'

import { api, type Target, type TargetImage } from '../lib/api'
import { AuthImage } from './AuthImage'
import { ImageViewerDialog } from './ImageViewerDialog'
import { Alert } from './ui'

/** Số ảnh tối thiểu một mẫu phải giữ (khớp WEB_MIN_TARGET_IMAGES mặc định của server). */
const MIN_IMAGES = 2
const MAX_PER_UPLOAD = 50

/**
 * Popup quản lý ảnh mẫu của một loại thuốc: xem lưới ảnh, bổ sung ảnh, xoá ảnh (bấm hai lần
 * để xác nhận). Mỗi thay đổi gọi `onChanged` với mẫu mới để bảng cập nhật số ảnh / ảnh đại diện.
 */
export function ManageImagesDialog({
  target,
  onChanged,
  onClose,
}: {
  target: Target
  onChanged: (target: Target) => void
  onClose: () => void
}) {
  const ref = useRef<HTMLDialogElement | null>(null)
  const fileRef = useRef<HTMLInputElement | null>(null)
  const [images, setImages] = useState<TargetImage[] | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [confirmId, setConfirmId] = useState<number | null>(null)
  const [viewerIndex, setViewerIndex] = useState<number | null>(null)

  useEffect(() => { ref.current?.showModal() }, [])

  async function load() {
    try {
      setImages(await api.listTargetImages(target.id))
    } catch (err) {
      setError(`Không tải được danh sách ảnh: ${(err as Error).message}`)
      setImages([])
    }
  }
  useEffect(() => { void load() }, [target.id])

  async function upload(files: File[]) {
    if (files.length === 0) return
    setError(null)
    setNotice(null)
    if (files.length > MAX_PER_UPLOAD) {
      setError(`Chỉ thêm tối đa ${MAX_PER_UPLOAD} ảnh mỗi lần (đang chọn ${files.length}).`)
      return
    }
    setBusy(true)
    try {
      const updated = await api.addTargetImages(target.id, files)
      onChanged(updated)
      setNotice(`Đã thêm ${files.length} ảnh.`)
      await load()
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBusy(false)
      if (fileRef.current) fileRef.current.value = ''
    }
  }

  async function remove(image: TargetImage) {
    if (confirmId !== image.id) {
      setConfirmId(image.id)
      return
    }
    setBusy(true)
    setError(null)
    setNotice(null)
    try {
      const updated = await api.deleteTargetImage(target.id, image.id)
      onChanged(updated)
      setNotice(`Đã xoá ảnh "${image.original_name}".`)
      setConfirmId(null)
      await load()
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const count = images?.length ?? target.image_count
  const canDelete = count > MIN_IMAGES

  return (
    <dialog
      ref={ref}
      className="log-dialog manage-images"
      aria-labelledby="manage-images-title"
      // React chuyển close/cancel của dialog con (ảnh lớn) lên đây: chỉ xử lý của chính popup này.
      onClose={(event) => { if (event.target === event.currentTarget) onClose() }}
      onClick={(event) => { if (event.target === ref.current && !busy) ref.current?.close() }}
    >
      <div className="log-dialog-head">
        <div>
          <div className="log-dialog-title" id="manage-images-title">Ảnh mẫu · {target.code}</div>
          <div className="hint">{target.name} · {count} ảnh · cần giữ ít nhất {MIN_IMAGES} ảnh</div>
        </div>
        <button type="button" className="btn secondary sm" onClick={() => ref.current?.close()} disabled={busy}>Đóng</button>
      </div>

      <div className="manage-images-toolbar">
        <input
          ref={fileRef}
          type="file"
          accept="image/jpeg,image/png,image/webp"
          multiple
          hidden
          onChange={(e) => void upload(Array.from(e.target.files ?? []))}
        />
        <button type="button" className="btn sm" disabled={busy} onClick={() => fileRef.current?.click()}>
          {busy ? 'Đang xử lý…' : 'Thêm ảnh…'}
        </button>
        <span className="hint">JPG/PNG/WebP, tối đa {MAX_PER_UPLOAD} ảnh mỗi lần. Ảnh đã có ở mẫu khác sẽ bị từ chối.</span>
      </div>

      <div className="manage-images-body">
        {error && <Alert variant="critical"><p>{error}</p></Alert>}
        {notice && !error && <p className="manage-images-notice" role="status">{notice}</p>}
        {images === null ? (
          <div className="empty"><span className="spinner" /></div>
        ) : images.length === 0 ? (
          <div className="empty">Mẫu này chưa có ảnh.</div>
        ) : (
          <ul className="manage-images-grid">
            {images.map((image, index) => {
              const confirming = confirmId === image.id
              return (
                <li key={image.id} className="manage-image">
                  <button type="button" className="manage-image-thumb" onClick={() => setViewerIndex(index)}
                    aria-label={`Xem lớn ảnh ${index + 1}: ${image.original_name}`}>
                    <AuthImage src={api.targetThumbPath(target.id, image.id)} alt={image.original_name} />
                    {index === 0 && <span className="thumb-more">Ảnh đại diện</span>}
                  </button>
                  <div className="manage-image-name" title={image.original_name}>{image.original_name}</div>
                  <button
                    type="button"
                    className={`btn sm ${confirming ? 'danger' : 'secondary'}`}
                    disabled={busy || !canDelete}
                    title={canDelete ? undefined : `Mẫu cần giữ ít nhất ${MIN_IMAGES} ảnh`}
                    onClick={() => void remove(image)}
                    onBlur={() => { if (confirming) setConfirmId(null) }}
                  >
                    {confirming ? 'Bấm lần nữa để xoá' : 'Xoá'}
                  </button>
                </li>
              )
            })}
          </ul>
        )}
      </div>

      {images && viewerIndex !== null && images.length > 0 && (
        <ImageViewerDialog
          targetId={target.id}
          title={`${target.code} · ${target.name}`}
          images={images}
          startIndex={viewerIndex}
          onClose={() => setViewerIndex(null)}
        />
      )}
    </dialog>
  )
}
