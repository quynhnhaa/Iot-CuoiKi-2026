import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react'
import { useNavigate } from 'react-router-dom'

import { Icon, type IconName } from '../components/Icon'
import type { NotificationLevel } from './api'

/**
 * Toast toàn hệ thống: kết quả của một thao tác (đã lưu, lỗi) và thông báo mới
 * từ backend đều hiện ở cùng một góc màn hình, ở mọi trang.
 *
 * Toast là thứ thoáng qua. Điều gì người dùng cần đọc lại sau thì phải nằm ở
 * chỗ khác nữa: lỗi tải trang vẫn là `Alert` trong trang, sự kiện hệ thống vẫn
 * nằm trong chuông thông báo.
 */

export type ToastInput = {
  level: NotificationLevel
  message: string
  title?: string
  /** Đường dẫn trong giao diện; có thì toast kèm nút «Xem». */
  link?: string | null
  /** Mili giây. Mặc định 6 giây, lỗi 10 giây vì cần thời gian đọc. */
  duration?: number
}

type Toast = ToastInput & { id: number }

type ToastOptions = Omit<ToastInput, 'level' | 'message'>

type ToastApi = {
  show: (toast: ToastInput) => number
  dismiss: (id: number) => void
  success: (message: string, options?: ToastOptions) => number
  error: (message: string, options?: ToastOptions) => number
  info: (message: string, options?: ToastOptions) => number
  warning: (message: string, options?: ToastOptions) => number
}

const ToastApiContext = createContext<ToastApi | null>(null)
const ToastListContext = createContext<Toast[]>([])

/** Nhiều hơn thế là một bức tường chữ; cái cũ nhất nhường chỗ. */
const MAX_VISIBLE = 4

export function ToastProvider({ children }: { children: ReactNode }) {
  const [toasts, setToasts] = useState<Toast[]>([])
  const nextId = useRef(1)

  const dismiss = useCallback((id: number) => {
    setToasts((current) => current.filter((toast) => toast.id !== id))
  }, [])

  const show = useCallback((toast: ToastInput) => {
    const id = nextId.current++
    setToasts((current) => [...current, { ...toast, id }].slice(-MAX_VISIBLE))
    return id
  }, [])

  // Tách hai context: trang chỉ gọi `toast.success(...)` không phải vẽ lại mỗi
  // khi danh sách toast đổi.
  const api = useMemo<ToastApi>(
    () => ({
      show,
      dismiss,
      success: (message, options) => show({ ...options, level: 'success', message }),
      error: (message, options) => show({ ...options, level: 'error', message }),
      info: (message, options) => show({ ...options, level: 'info', message }),
      warning: (message, options) => show({ ...options, level: 'warning', message }),
    }),
    [show, dismiss],
  )

  return (
    <ToastApiContext.Provider value={api}>
      <ToastListContext.Provider value={toasts}>{children}</ToastListContext.Provider>
    </ToastApiContext.Provider>
  )
}

export function useToast(): ToastApi {
  const context = useContext(ToastApiContext)
  if (!context) throw new Error('useToast phải nằm trong ToastProvider')
  return context
}

const LEVEL_LOOK: Record<NotificationLevel, { icon: IconName; label: string }> = {
  info: { icon: 'info', label: 'Thông tin' },
  success: { icon: 'check', label: 'Thành công' },
  warning: { icon: 'alert', label: 'Cảnh báo' },
  error: { icon: 'ban', label: 'Lỗi' },
}

export const NOTIFICATION_LEVEL_LOOK = LEVEL_LOOK

function ToastCard({ toast }: { toast: Toast }) {
  const { dismiss } = useToast()
  const navigate = useNavigate()
  const [paused, setPaused] = useState(false)
  const look = LEVEL_LOOK[toast.level]
  const duration = toast.duration ?? (toast.level === 'error' ? 10_000 : 6_000)

  // Rê chuột hoặc focus vào toast thì dừng đếm: không ai muốn dòng chữ biến
  // mất giữa lúc đang đọc. Rời ra thì đếm lại từ đầu.
  useEffect(() => {
    if (paused) return
    const timer = window.setTimeout(() => dismiss(toast.id), duration)
    return () => window.clearTimeout(timer)
  }, [paused, duration, dismiss, toast.id])

  return (
    <div
      className={`toast ${toast.level}`}
      // Lỗi cắt ngang trình đọc màn hình; các loại khác đợi tới lượt.
      role={toast.level === 'error' ? 'alert' : 'status'}
      onMouseEnter={() => setPaused(true)}
      onMouseLeave={() => setPaused(false)}
      onFocus={() => setPaused(true)}
      onBlur={() => setPaused(false)}
    >
      <span className="toast-icon">
        <Icon name={look.icon} size={16} />
      </span>
      <div className="toast-body">
        {/* Màu không đứng một mình: không có tiêu đề thì nhãn mức độ thay chỗ. */}
        <div className="toast-title">{toast.title ?? look.label}</div>
        <div className="toast-message">{toast.message}</div>
        {toast.link && (
          <button
            type="button"
            className="btn-link"
            onClick={() => {
              navigate(toast.link!)
              dismiss(toast.id)
            }}
          >
            Xem
          </button>
        )}
      </div>
      <button
        type="button"
        className="btn icon-only toast-close"
        aria-label="Đóng thông báo"
        onClick={() => dismiss(toast.id)}
      >
        <Icon name="close" size={14} />
      </button>
    </div>
  )
}

/** Chỗ vẽ toast. Đặt trong router (nút «Xem» cần `useNavigate`). */
export function ToastViewport() {
  const toasts = useContext(ToastListContext)
  return (
    <div className="toast-region" aria-label="Thông báo">
      {toasts.map((toast) => (
        <ToastCard key={toast.id} toast={toast} />
      ))}
    </div>
  )
}
