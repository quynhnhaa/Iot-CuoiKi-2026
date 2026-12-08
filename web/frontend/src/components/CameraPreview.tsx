import { useEffect, useRef, useState } from 'react'

import { AuthImage } from './AuthImage'

/** Nghỉ giữa 2 lần lấy ảnh camera (ms), tính từ lúc ảnh trước về xong. */
const PREVIEW_EVERY = 1500
/** Mặc định: không đụng chuột / phím / cuộn trong ngần này (ms) thì ngừng lấy ảnh, đụng lại thì lấy tiếp. */
const PREVIEW_IDLE_AFTER = 2 * 60 * 1000
/** Một lần lấy ảnh chờ tối đa ngần này (ms); quá thì huỷ và hẹn lần sau, không đứng hẳn. */
const PREVIEW_TIMEOUT = 8000

/**
 * Ảnh camera hiện tại của Pi, tự làm mới (trang Cấu hình máy, nút "Xem camera" ở trang mẻ). Chỉnh EV / cân bằng trắng / zoom mà
 * không nhìn thấy ảnh thì là chỉnh mù; lưu xong vài giây là thấy kết quả ở đây.
 *
 * Pi chỉ chụp + nén ảnh khi trang hỏi, nên để Pi không làm việc vô ích, trang
 * CHỈ hỏi khi có người đang nhìn: rời trang, ẩn tab, cuộn ảnh ra khỏi màn hình,
 * bỏ máy không đụng tới một lúc (mặc định 2 phút), hoặc bấm "Tạm dừng ảnh" -> ngừng hỏi hẳn.
 * `overlay`: Pi vẽ thêm khung / nhãn của lần predict gần nhất (trang mẻ).
 * `caption`: dòng chữ dưới ảnh khi đang làm mới (trang mẻ ghi máy đang làm gì, khung có khớp không).
 * Mỗi lần chỉ có một lần hỏi: ảnh trước về xong mới hẹn lần sau (mạng chậm không dồn yêu cầu).
 */
export function CameraPreview({
  overlay = false,
  idleAfterMs = PREVIEW_IDLE_AFTER,
  caption,
}: { overlay?: boolean; idleAfterMs?: number; caption?: string } = {}) {
  const box = useRef<HTMLDivElement>(null)
  const [tick, setTick] = useState(0)
  const [paused, setPaused] = useState(false)
  const [idle, setIdle] = useState(false)
  const [tabVisible, setTabVisible] = useState(() => !document.hidden)
  const [inView, setInView] = useState(true)
  const active = !paused && !idle && tabVisible && inView
  const activeRef = useRef(active)
  activeRef.current = active
  const timer = useRef<number | undefined>(undefined)

  // Tab ẩn / hiện.
  useEffect(() => {
    const onChange = () => setTabVisible(!document.hidden)
    document.addEventListener('visibilitychange', onChange)
    return () => document.removeEventListener('visibilitychange', onChange)
  }, [])

  // Ảnh có nằm trong màn hình không (cuộn xuống nhóm khác thì thôi).
  useEffect(() => {
    const element = box.current
    if (!element || typeof IntersectionObserver === 'undefined') return
    const observer = new IntersectionObserver(([entry]) => setInView(entry.isIntersecting))
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  // Không ai đụng tới trang 2 phút -> nghỉ; đụng lại -> lấy tiếp.
  useEffect(() => {
    let last = Date.now()
    const touch = () => {
      last = Date.now()
      setIdle(false)
    }
    const events = ['pointermove', 'pointerdown', 'keydown', 'wheel', 'scroll', 'touchstart'] as const
    events.forEach((name) => window.addEventListener(name, touch, { passive: true }))
    const check = window.setInterval(() => {
      if (Date.now() - last > idleAfterMs) setIdle(true)
    }, 10_000)
    return () => {
      events.forEach((name) => window.removeEventListener(name, touch))
      window.clearInterval(check)
    }
  }, [idleAfterMs])

  // Vừa được phép lấy lại (hiện tab, cuộn tới, bấm Tiếp tục...) -> lấy ảnh mới ngay.
  // Chỉ khi chuyển từ nghỉ sang chạy: lúc mới mở trang ảnh đầu đã tự tải, không hỏi 2 lần.
  const wasActive = useRef(active)
  useEffect(() => {
    if (active === wasActive.current) return
    wasActive.current = active
    window.clearTimeout(timer.current)
    if (active) setTick((value) => value + 1)
  }, [active])

  useEffect(() => () => window.clearTimeout(timer.current), [])

  // Ảnh trước về xong (được hay lỗi) mới hẹn lần sau.
  const scheduleNext = () => {
    window.clearTimeout(timer.current)
    if (!activeRef.current) return
    timer.current = window.setTimeout(() => {
      if (activeRef.current) setTick((value) => value + 1)
    }, PREVIEW_EVERY)
  }

  const status = paused
    ? 'Đã tạm dừng ảnh'
    : idle
      ? 'Đã ngừng làm mới vì không có thao tác — di chuột để tiếp tục'
      : !tabVisible || !inView
        ? 'Ngừng làm mới khi không nhìn thấy ảnh'
        : caption ?? 'Ảnh trực tiếp, làm mới khoảng 1,5 giây một lần'

  return (
    <div className="camera-preview" ref={box}>
      <AuthImage
        src={overlay ? '/api/machine/camera-preview?overlay=true' : '/api/machine/camera-preview'}
        version={String(tick)}
        alt="Ảnh camera hiện tại của máy đếm"
        keepPrevious
        onSettled={scheduleNext}
        timeoutMs={PREVIEW_TIMEOUT}
      />
      <div className="camera-preview-bar">
        <span className="hint">{status}</span>
        <button type="button" className="btn ghost sm" onClick={() => setPaused((value) => !value)}>
          {paused ? 'Tiếp tục' : 'Tạm dừng ảnh'}
        </button>
      </div>
    </div>
  )
}
