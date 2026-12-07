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

import { api, type AppNotification } from './api'
import { useAuth } from './auth'
import { useToast } from './toast'

/**
 * Hộp thư thông báo của người đang đăng nhập.
 *
 * Backend không có kênh đẩy, nên ở đây hỏi định kỳ. Lần đầu lấy cả hộp thư làm
 * mốc; các lần sau chỉ hỏi phần mới hơn (`after_id`) và hiện phần đó thành
 * toast — nhờ vậy vừa đăng nhập không bị dội một loạt toast về chuyện cũ.
 */

const POLL_MS = 10_000
const KEEP = 50

type NotificationState = {
  items: AppNotification[]
  unreadCount: number
  markRead: (id: number) => void
  markAllRead: () => void
  /** Hỏi ngay, không đợi nhịp kế tiếp — gọi sau một thao tác vừa sinh thông báo. */
  refresh: () => void
}

const NotificationContext = createContext<NotificationState | null>(null)

export function NotificationProvider({ children }: { children: ReactNode }) {
  const { user } = useAuth()
  const toast = useToast()
  const [items, setItems] = useState<AppNotification[]>([])
  const [unreadCount, setUnreadCount] = useState(0)
  // null = chưa có mốc (lần hỏi đầu tiên của phiên này).
  const latestId = useRef<number | null>(null)
  const inFlight = useRef(false)
  // Tăng mỗi lần người dùng tự đánh dấu đã đọc; xem `poll`.
  const mutations = useRef(0)
  const itemsRef = useRef(items)
  itemsRef.current = items
  const userId = user?.id ?? null

  const poll = useCallback(async () => {
    // Hai lần hỏi chồng nhau sẽ nhận cùng một phần mới và hiện toast hai lần.
    if (inFlight.current) return
    inFlight.current = true
    try {
      const startedAt = mutations.current
      const baseline = latestId.current === null
      const data = await api.listNotifications(
        baseline ? { limit: KEEP } : { after_id: latestId.current ?? 0 },
      )
      const newest = data.items[0]?.id ?? 0
      latestId.current = Math.max(latestId.current ?? 0, newest)
      // Câu trả lời này được hỏi trước khi người dùng vừa đánh dấu đã đọc thì
      // con số trong nó đã cũ; giữ số đang hiện, nhịp sau sẽ khớp lại.
      if (startedAt === mutations.current) setUnreadCount(data.unread_count)
      if (baseline) {
        setItems(data.items)
        return
      }
      if (data.items.length === 0) return
      setItems((current) => [...data.items, ...current].slice(0, KEEP))
      // Cũ trước, mới sau — đúng thứ tự sự việc xảy ra.
      for (const item of [...data.items].reverse()) {
        // Việc mình vừa làm thì trang đã tự báo kết quả; không nhắc lại.
        if (item.is_own || item.is_read) continue
        toast.show({ level: item.level, title: item.title, message: item.message, link: item.link })
      }
    } catch {
      // Mất mạng một nhịp thì nhịp sau hỏi lại; 401 đã có api.ts lo.
    } finally {
      inFlight.current = false
    }
  }, [toast])

  useEffect(() => {
    latestId.current = null
    setItems([])
    setUnreadCount(0)
    if (userId === null) return

    void poll()
    const timer = window.setInterval(() => {
      // Tab đang ẩn thì không hỏi; quay lại là hỏi ngay.
      if (!document.hidden) void poll()
    }, POLL_MS)
    function onVisible() {
      if (!document.hidden) void poll()
    }
    document.addEventListener('visibilitychange', onVisible)
    return () => {
      window.clearInterval(timer)
      document.removeEventListener('visibilitychange', onVisible)
    }
  }, [userId, poll])

  const markRead = useCallback(
    (id: number) => {
      const target = itemsRef.current.find((item) => item.id === id)
      if (!target || target.is_read) return
      // Cập nhật giao diện trước, rồi hỏi lại để khớp với backend.
      mutations.current += 1
      setItems((current) =>
        current.map((item) => (item.id === id ? { ...item, is_read: true } : item)),
      )
      setUnreadCount((count) => Math.max(0, count - 1))
      void api
        .markNotificationRead(id)
        .catch(() => undefined)
        .finally(() => void poll())
    },
    [poll],
  )

  const markAllRead = useCallback(() => {
    mutations.current += 1
    setItems((current) => current.map((item) => (item.is_read ? item : { ...item, is_read: true })))
    setUnreadCount(0)
    void api
      .markAllNotificationsRead()
      .catch(() => undefined)
      .finally(() => void poll())
  }, [poll])

  const value = useMemo<NotificationState>(
    () => ({ items, unreadCount, markRead, markAllRead, refresh: () => void poll() }),
    [items, unreadCount, markRead, markAllRead, poll],
  )

  return <NotificationContext.Provider value={value}>{children}</NotificationContext.Provider>
}

export function useNotifications(): NotificationState {
  const context = useContext(NotificationContext)
  if (!context) throw new Error('useNotifications phải nằm trong NotificationProvider')
  return context
}
