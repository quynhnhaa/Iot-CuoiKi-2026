import { useEffect, useMemo, useRef, useState } from 'react'

import { api, targetLabel, type Target, type TargetImage } from '../lib/api'
import { AuthImage } from './AuthImage'
import { ImageViewerDialog } from './ImageViewerDialog'
import { Alert } from './ui'

/**
 * Popup chọn loại thuốc trước khi tạo yêu cầu train. Mặc định chọn mọi loại có ảnh mẫu.
 * Code train đếm lớp theo nhãn AI (trống thì mã thuốc), nên cần ít nhất 2 nhãn khác nhau.
 * `onSubmit` ném lỗi thì popup giữ nguyên lựa chọn và hiện lỗi; thành công thì người gọi đóng popup.
 */
export function TrainTargetsDialog({
  targets,
  version,
  recognizerLabel,
  onSubmit,
  onClose,
}: {
  targets: Target[]
  version: string
  recognizerLabel: string
  onSubmit: (targetIds: number[]) => Promise<void>
  onClose: () => void
}) {
  const ref = useRef<HTMLDialogElement | null>(null)
  const trainable = useMemo(() => targets.filter((t) => t.image_count > 0), [targets])
  const [selected, setSelected] = useState<Set<number>>(() => new Set(trainable.map((t) => t.id)))
  const [openingViewer, setOpeningViewer] = useState<number | null>(null)
  const [viewer, setViewer] = useState<{ target: Target; images: TargetImage[]; index: number } | null>(null)
  const [submitting, setSubmitting] = useState(false)
  // Đọc trong sự kiện close của trình duyệt, nên cần giá trị mới nhất, không phải giá trị lúc render.
  const submittingRef = useRef(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => { ref.current?.showModal() }, [])

  // Danh sách ảnh đầy đủ chỉ tải khi mở ảnh lớn; ô đại diện dùng ảnh thu nhỏ của ảnh đầu tiên.
  async function openViewer(target: Target) {
    if (openingViewer !== null) return
    setOpeningViewer(target.id)
    setError(null)
    try {
      const list = await api.listTargetImages(target.id)
      if (list.length > 0) setViewer({ target, images: list, index: 0 })
    } catch (err) {
      setError(`Không tải được ảnh của ${target.code}: ${(err as Error).message}`)
    } finally {
      setOpeningViewer(null)
    }
  }

  const chosen = trainable.filter((t) => selected.has(t.id))
  const labels = new Set(chosen.map(targetLabel))
  const imageTotal = chosen.reduce((sum, t) => sum + t.image_count, 0)
  const blockReason =
    chosen.length === 0 ? 'Chưa chọn loại thuốc nào.'
      : labels.size < 2 ? `Cần ít nhất 2 nhãn AI khác nhau (đang có ${labels.size}: ${[...labels].join(', ')}).`
        : null

  const toggle = (id: number) => setSelected((prev) => {
    const next = new Set(prev)
    if (next.has(id)) next.delete(id)
    else next.add(id)
    return next
  })

  async function submit() {
    if (blockReason || submittingRef.current) return
    submittingRef.current = true
    setSubmitting(true)
    setError(null)
    try {
      await onSubmit(chosen.map((t) => t.id))
    } catch (err) {
      setError((err as Error).message)
      submittingRef.current = false
      setSubmitting(false)
    }
  }

  const close = () => { if (!submitting) ref.current?.close() }

  return (
    <dialog
      ref={ref}
      className="log-dialog train-dialog"
      aria-labelledby="train-dialog-title"
      // React chuyển close/cancel của dialog con (ảnh lớn) lên đây: chỉ xử lý của chính popup này.
      onClose={(event) => {
        if (event.target !== event.currentTarget) return
        // Chrome có thể đóng dialog bằng Esc dù cancel đã bị chặn (Esc lần hai). Đang gửi thì
        // mở lại, để kết quả (nhất là lỗi từ server) vẫn hiện cho người dùng.
        if (submittingRef.current) { ref.current?.showModal(); return }
        onClose()
      }}
      onCancel={(event) => { if (event.target === event.currentTarget && submitting) event.preventDefault() }}
      onClick={(event) => { if (event.target === ref.current) close() }}
    >
      <div className="log-dialog-head">
        <div>
          <div className="log-dialog-title" id="train-dialog-title">Chọn thuốc để train · v{version}</div>
          <div className="hint">Model nhận diện: {recognizerLabel}</div>
        </div>
        <button type="button" className="btn secondary sm" onClick={close} disabled={submitting}>Đóng</button>
      </div>

      <div className="train-dialog-toolbar">
        <span className="train-dialog-count" aria-live="polite">
          Đã chọn <strong>{chosen.length}/{trainable.length}</strong> loại · {imageTotal} ảnh · {labels.size} nhãn AI
        </span>
        <div className="actions">
          <button type="button" className="btn secondary sm" disabled={submitting || chosen.length === trainable.length}
            onClick={() => setSelected(new Set(trainable.map((t) => t.id)))}>Chọn tất cả</button>
          <button type="button" className="btn secondary sm" disabled={submitting || chosen.length === 0}
            onClick={() => setSelected(new Set())}>Bỏ chọn tất cả</button>
        </div>
      </div>

      <div className="train-dialog-list">
        {targets.length === 0 && <div className="empty">Chưa có loại thuốc nào.</div>}
        <ul>
          {targets.map((target) => {
            const enabled = target.image_count > 0
            const checked = enabled && selected.has(target.id)
            return (
              <li key={target.id} className={`train-row${checked ? ' is-checked' : ''}${enabled ? '' : ' is-disabled'}`}>
                <label className="train-row-pick">
                  <input type="checkbox" checked={checked} disabled={!enabled || submitting}
                    onChange={() => toggle(target.id)} />
                  <span className="train-row-text">
                    <span className="cell-strong">{target.code}</span>
                    <span className="train-row-name">{target.name}</span>
                    <span className="hint">
                      Nhãn AI: {targetLabel(target)} · {enabled ? `${target.image_count} ảnh` : 'chưa có ảnh mẫu, không train được'}
                    </span>
                  </span>
                </label>
                <div className="train-row-thumb">
                  {enabled && target.cover_image_id !== null && (
                    <button type="button" className="thumb-button"
                      aria-label={`Xem ảnh lớn ${target.code} (${target.image_count} ảnh)`}
                      aria-busy={openingViewer === target.id}
                      onClick={() => void openViewer(target)}>
                      <AuthImage src={api.targetThumbPath(target.id, target.cover_image_id)} alt={`Ảnh mẫu ${target.code}`} />
                      {target.image_count > 1 && <span className="thumb-more">+{target.image_count - 1}</span>}
                      {openingViewer === target.id && <span className="thumb-loading"><span className="spinner sm" /></span>}
                    </button>
                  )}
                </div>
              </li>
            )
          })}
        </ul>
      </div>

      <div className="train-dialog-foot">
        <Alert variant="caution">
          <p>Model mới chỉ nhận ra các loại được chọn. Nếu xuất bản xuống Pi, loại bỏ chọn sẽ không còn nhận diện được.</p>
        </Alert>
        {error && <Alert variant="critical"><p>{error}</p></Alert>}
        <div className="train-dialog-actions">
          {blockReason && <span className="hint">{blockReason}</span>}
          <button type="button" className="btn secondary" onClick={close} disabled={submitting}>Huỷ</button>
          <button type="button" className="btn" onClick={() => void submit()} disabled={Boolean(blockReason) || submitting}>
            {submitting ? 'Đang gửi…' : `Train ${chosen.length} loại`}
          </button>
        </div>
      </div>

      {viewer && (
        <ImageViewerDialog
          targetId={viewer.target.id}
          title={`${viewer.target.code} · ${viewer.target.name}`}
          images={viewer.images}
          startIndex={viewer.index}
          onClose={() => setViewer(null)}
        />
      )}
    </dialog>
  )
}
