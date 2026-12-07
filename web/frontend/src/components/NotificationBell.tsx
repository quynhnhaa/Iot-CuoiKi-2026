import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'

import type { AppNotification } from '../lib/api'
import { parseUtcDate } from '../lib/date'
import { useNotifications } from '../lib/notifications'
import { NOTIFICATION_LEVEL_LOOK } from '../lib/toast'
import { Icon } from './Icon'

function timeAgo(iso: string): string {
  const then = parseUtcDate(iso)
  const minutes = Math.floor((Date.now() - then.getTime()) / 60_000)
  if (minutes < 1) return 'Vừa xong'
  if (minutes < 60) return `${minutes} phút trước`
  const hours = Math.floor(minutes / 60)
  if (hours < 24) return `${hours} giờ trước`
  return then.toLocaleString('vi-VN', { dateStyle: 'short', timeStyle: 'short' })
}

export function NotificationBell() {
  const { items, unreadCount, markRead, markAllRead } = useNotifications()
  const navigate = useNavigate()
  const [open, setOpen] = useState(false)
  const containerRef = useRef<HTMLDivElement>(null)

  // Cùng hành vi với menu người dùng: bấm ra ngoài hoặc Esc thì đóng.
  useEffect(() => {
    if (!open) return
    function onPointerDown(event: MouseEvent) {
      if (!containerRef.current?.contains(event.target as Node)) setOpen(false)
    }
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === 'Escape') setOpen(false)
    }
    document.addEventListener('mousedown', onPointerDown)
    document.addEventListener('keydown', onKeyDown)
    return () => {
      document.removeEventListener('mousedown', onPointerDown)
      document.removeEventListener('keydown', onKeyDown)
    }
  }, [open])

  function openItem(item: AppNotification) {
    markRead(item.id)
    if (item.link) {
      navigate(item.link)
      setOpen(false)
    }
  }

  const badge = unreadCount > 99 ? '99+' : String(unreadCount)

  return (
    <div className="user-menu" ref={containerRef}>
      <button
        type="button"
        className="btn icon-only bell-trigger"
        aria-expanded={open}
        aria-haspopup="true"
        aria-label={unreadCount > 0 ? `Thông báo, ${unreadCount} chưa đọc` : 'Thông báo'}
        onClick={() => setOpen((value) => !value)}
      >
        <Icon name="bell" size={19} />
        {unreadCount > 0 && <span className="bell-badge nums">{badge}</span>}
      </button>

      {open && (
        <div className="dropdown notification-panel">
          <div className="notification-panel-head">
            <span className="dropdown-head-name">Thông báo</span>
            <button
              type="button"
              className="btn-link"
              disabled={unreadCount === 0}
              onClick={markAllRead}
            >
              Đánh dấu đã đọc tất cả
            </button>
          </div>

          {items.length === 0 ? (
            <div className="notification-empty">
              <Icon name="inbox" size={20} />
              <span>Chưa có thông báo nào.</span>
            </div>
          ) : (
            <ul className="notification-list">
              {items.map((item) => {
                const look = NOTIFICATION_LEVEL_LOOK[item.level]
                return (
                  <li key={item.id}>
                    <button
                      type="button"
                      className={`notification-item${item.is_read ? '' : ' unread'}`}
                      onClick={() => openItem(item)}
                    >
                      <span className={`toast-icon ${item.level}`} title={look.label}>
                        <Icon name={look.icon} size={15} />
                      </span>
                      <span className="notification-text">
                        <span className="notification-title">
                          {item.title}
                          {!item.is_read && <span className="sr-only"> (chưa đọc)</span>}
                        </span>
                        <span className="notification-message">{item.message}</span>
                        <span className="notification-time">{timeAgo(item.created_at)}</span>
                      </span>
                      {!item.is_read && <span className="notification-dot" aria-hidden="true" />}
                    </button>
                  </li>
                )
              })}
            </ul>
          )}
        </div>
      )}
    </div>
  )
}
