import { useEffect, useRef, useState } from 'react'

import { type TrayObject } from '../lib/api'
import { loadSharedBlob } from '../lib/sharedImage'
import { Badge } from './ui'

export type PillVerdict = 'correct' | 'wrong' | 'broken'

const VERDICT_LOOK: Record<PillVerdict, { status: 'good' | 'critical' | 'warning'; label: string }> = {
  correct: { status: 'good', label: 'Đúng thuốc' },
  wrong: { status: 'critical', label: 'Sai thuốc' },
  broken: { status: 'warning', label: 'Viên hư' },
}

type TrayImage = { url: string; width: number; height: number }

/** Ảnh chốt khay (dùng chung lần tải với mục "Ảnh theo khay"), kèm kích thước thật để cắt từng viên. */
function useTrayImage(src: string | null, version?: string): TrayImage | null {
  const [image, setImage] = useState<TrayImage | null>(null)
  useEffect(() => {
    setImage(null)
    if (!src) return
    let cancelled = false
    let url: string | null = null
    const load = src.startsWith('/api/')
      ? loadSharedBlob(src, version).then((blob) => {
        if (cancelled) throw new Error('cancelled')
        return (url = URL.createObjectURL(blob))
      })
      : Promise.resolve(src)
    load.then((objectUrl) => {
      const img = new Image()
      img.onload = () => { if (!cancelled) setImage({ url: objectUrl, width: img.naturalWidth, height: img.naturalHeight }) }
      img.src = objectUrl
    }).catch(() => undefined)
    return () => {
      cancelled = true
      if (url) URL.revokeObjectURL(url)
    }
  }, [src, version])
  return image
}

/**
 * Khung từng viên vẽ đè lên ảnh khay (ảnh máy gửi là ảnh sạch, web tự vẽ). Đặt trong khung position: relative
 * ôm sát ảnh; bbox tỉ lệ 0-1 nên đúng ở mọi cỡ hiển thị. Màu theo kết luận so với mẫu của mẻ.
 */
export function PillBoxes({ objects, verdict, selectedId, labels = true }: {
  objects: TrayObject[]
  verdict: (pill: TrayObject) => PillVerdict
  selectedId?: number
  labels?: boolean
}) {
  return <>{objects.filter((pill) => pill.bbox).map((pill) => {
    const [x, y, w, h] = pill.bbox as number[]
    const selected = selectedId === pill.id
    return <span key={pill.id}
      className={`pill-box is-${verdict(pill)}${selected ? ' is-selected' : ''}${selectedId != null && !selected ? ' is-dim' : ''}${y < 0.05 ? ' label-inside' : ''}`}
      style={{ left: `${x * 100}%`, top: `${y * 100}%`, width: `${w * 100}%`, height: `${h * 100}%` }}>
      {labels && <span className="pill-box-label">#{pill.id} {pill.label ?? '?'}</span>}
    </span>
  })}</>
}

/** Ô vuông cắt đúng viên từ ảnh khay (nới 20% quanh khung), không cần tải ảnh riêng từng viên. */
function PillThumb({ image, bbox, alt, large = false }: { image: TrayImage | null; bbox: number[] | null; alt: string; large?: boolean }) {
  const className = large ? 'pill-thumb large' : 'pill-thumb'
  if (!image || !bbox) return <span className={`${className} empty`} aria-label={alt} />
  const [x, y, w, h] = bbox
  const { width: iw, height: ih } = image
  // Cạnh ô vuông (pixel ảnh): cạnh dài của khung + 20% lề, không lớn hơn ảnh.
  const side = Math.min(Math.max(w * iw, h * ih) * 1.2, iw, ih)
  const cx = (x + w / 2) * iw
  const cy = (y + h / 2) * ih
  const left = Math.min(Math.max(cx - side / 2, 0), iw - side)
  const top = Math.min(Math.max(cy - side / 2, 0), ih - side)
  const sw = side / iw
  const sh = side / ih
  const style = {
    backgroundImage: `url(${image.url})`,
    backgroundSize: `${100 / sw}% ${100 / sh}%`,
    backgroundPosition: `${sw >= 1 ? 0 : (left / iw / (1 - sw)) * 100}% ${sh >= 1 ? 0 : (top / ih / (1 - sh)) * 100}%`,
  }
  return <span className={className} role="img" aria-label={alt} style={style} />
}

/** Popup xem viên: ảnh viên phóng to + cả khay có khung đánh dấu viên + thông tin. Esc / bấm nền / Đóng để tắt. */
function PillDialog({ tray, pill, objects, image, verdict, onClose }: {
  tray: number
  pill: TrayObject
  objects: TrayObject[]
  image: TrayImage | null
  verdict: (pill: TrayObject) => PillVerdict
  onClose: () => void
}) {
  const look = VERDICT_LOOK[verdict(pill)]
  const ref = useRef<HTMLDialogElement | null>(null)
  useEffect(() => { ref.current?.showModal() }, [])
  const box = pill.bbox
  return (
    <dialog ref={ref} className="log-dialog pill-dialog" onClose={onClose}
      onClick={(event) => { if (event.target === ref.current) ref.current?.close() }}>
      <div className="log-dialog-head">
        <div>
          <div className="log-dialog-title">Viên #{pill.id} · Khay {tray}</div>
          <div className="hint">Ảnh cắt từ ảnh chốt khay máy chụp</div>
        </div>
        <button type="button" className="btn secondary sm" onClick={() => ref.current?.close()}>Đóng</button>
      </div>
      <div className="pill-dialog-body">
        <div className="pill-dialog-zoom">
          <PillThumb image={image} bbox={box} alt={`Viên #${pill.id} khay ${tray} phóng to`} large />
          <dl className="pill-dialog-meta">
            <div><dt>Nhãn AI</dt><dd>{pill.label ?? 'không rõ'}</dd></div>
            <div><dt>Độ tin cậy</dt><dd>{percent(pill.confidence)}</dd></div>
            <div><dt>Kết luận</dt><dd><Badge status={look.status}>{look.label}</Badge></dd></div>
            <div><dt>Khả năng lỗi</dt><dd>{percent(pill.p_defect)}{pill.defect ? ` · ${pill.defect}` : ''}</dd></div>
          </dl>
        </div>
        <div className="pill-dialog-tray">
          <div className="hint">Vị trí trong khay {tray}</div>
          {image ? <div className="pill-dialog-frame">
            <img src={image.url} alt={`Ảnh chốt khay ${tray}`} />
            <PillBoxes objects={objects} verdict={verdict} selectedId={pill.id} labels={false} />
          </div> : <div className="tray-image-empty">Chưa có ảnh cho khay này</div>}
        </div>
      </div>
    </dialog>
  )
}

function percent(value: number | null | undefined) {
  return value == null ? '—' : `${(value * 100).toFixed(1)}%`
}

/** Các dòng "Từng viên" của một khay: ảnh cắt từ ảnh chốt khay + nhãn + kết luận theo mẫu của mẻ. */
export function TrayPillRows({
  tray,
  objects,
  imagePath,
  version,
  verdict,
}: {
  tray: number
  objects: TrayObject[]
  imagePath: string | null
  version?: string
  verdict: (pill: TrayObject) => PillVerdict
}) {
  const image = useTrayImage(imagePath, version)
  const [opened, setOpened] = useState<TrayObject | null>(null)
  return <>{objects.map((pill) => {
    const look = VERDICT_LOOK[verdict(pill)]
    return <tr key={`${tray}-${pill.id}`}>
      <td><button type="button" className="pill-thumb-button" title="Bấm để xem lớn" aria-label={`Xem lớn viên #${pill.id} khay ${tray}`}
        onClick={() => setOpened(pill)}>
        <PillThumb image={image} bbox={pill.bbox} alt={`Viên #${pill.id} khay ${tray}`} />
      </button></td>
      <td className="num">{pill.id}</td>
      <td>Khay {tray}</td>
      <td className="pill-label">{pill.label ?? 'không rõ'}</td>
      <td className="num">{percent(pill.confidence)}</td>
      <td><Badge status={look.status}>{look.label}</Badge></td>
      <td className="num hint">{percent(pill.p_defect)}</td>
    </tr>
  })}
  {opened && <tr className="pill-dialog-row"><td colSpan={7}>
    <PillDialog tray={tray} pill={opened} objects={objects} image={image} verdict={verdict} onClose={() => setOpened(null)} />
  </td></tr>}</>
}
