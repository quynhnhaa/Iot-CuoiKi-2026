import { useEffect, useState } from 'react'

import { api, type TrayObject } from '../lib/api'
import { Badge } from './ui'

export type PillVerdict = 'correct' | 'wrong' | 'broken'

const VERDICT_LOOK: Record<PillVerdict, { status: 'good' | 'critical' | 'warning'; label: string }> = {
  correct: { status: 'good', label: 'Đúng thuốc' },
  wrong: { status: 'critical', label: 'Sai thuốc' },
  broken: { status: 'warning', label: 'Viên bể' },
}

type TrayImage = { url: string; width: number; height: number }

/** Tải ảnh chốt khay (cần token) một lần cho cả khay, kèm kích thước thật để cắt từng viên. */
function useTrayImage(src: string | null, version?: string): TrayImage | null {
  const [image, setImage] = useState<TrayImage | null>(null)
  useEffect(() => {
    setImage(null)
    if (!src) return
    let cancelled = false
    let url: string | null = null
    const controller = new AbortController()
    const load = src.startsWith('/api/')
      ? api.getProtectedFile(src, controller.signal).then((blob) => (url = URL.createObjectURL(blob)))
      : Promise.resolve(src)
    load.then((objectUrl) => {
      const img = new Image()
      img.onload = () => { if (!cancelled) setImage({ url: objectUrl, width: img.naturalWidth, height: img.naturalHeight }) }
      img.src = objectUrl
    }).catch(() => undefined)
    return () => {
      cancelled = true
      controller.abort()
      if (url) URL.revokeObjectURL(url)
    }
  }, [src, version])
  return image
}

/** Ô vuông cắt đúng viên từ ảnh khay (nới 20% quanh khung), không cần tải ảnh riêng từng viên. */
function PillThumb({ image, bbox, alt }: { image: TrayImage | null; bbox: number[] | null; alt: string }) {
  if (!image || !bbox) return <span className="pill-thumb empty" aria-label={alt} />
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
  return <span className="pill-thumb" role="img" aria-label={alt} style={style} />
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
  return <>{objects.map((pill) => {
    const look = VERDICT_LOOK[verdict(pill)]
    return <tr key={`${tray}-${pill.id}`}>
      <td><PillThumb image={image} bbox={pill.bbox} alt={`Viên #${pill.id} khay ${tray}`} /></td>
      <td className="num">{pill.id}</td>
      <td>Khay {tray}</td>
      <td className="pill-label">{pill.label ?? 'không rõ'}</td>
      <td className="num">{percent(pill.confidence)}</td>
      <td><Badge status={look.status}>{look.label}</Badge></td>
      <td className="num hint">{percent(pill.p_defect)}</td>
    </tr>
  })}</>
}
