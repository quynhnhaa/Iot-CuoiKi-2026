/**
 * Chuẩn hóa chuỗi ISO từ backend về UTC trước khi khởi tạo `Date`:
 * nếu chuỗi thiếu hậu tố múi giờ (`Z` hoặc `±HH:MM`), `new Date()` của trình duyệt
 * sẽ hiểu nhầm là giờ máy cục bộ (lệch 7 tiếng ở Việt Nam).
 */
export function parseUtcDate(iso: string): Date {
  const normalized = /[zZ]|[+-]\d{2}:?\d{2}$/.test(iso) ? iso : `${iso}Z`
  return new Date(normalized)
}

export function formatUtcTime(iso: string | null | undefined): string {
  if (!iso) return '—'
  return parseUtcDate(iso).toLocaleString('vi-VN')
}
