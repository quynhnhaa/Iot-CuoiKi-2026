import { api } from './api'

/**
 * Tải ảnh cần đăng nhập MỘT lần rồi dùng chung (vd ảnh chốt khay: mục "Ảnh theo khay" và mục
 * "Từng viên" cùng cần). fetch kèm token không được trình duyệt cache như <img>, nên tự giữ blob.
 * Khoá = đường dẫn + phiên bản (updated_at): ảnh đổi thì phiên bản đổi -> tải lại.
 * Lần tải dùng chung không huỷ theo từng người dùng (người khác còn chờ); lỗi thì bỏ khỏi cache để lần sau thử lại.
 */
const MAX_ENTRIES = 8
const cache = new Map<string, Promise<Blob>>()

export function loadSharedBlob(src: string, version?: string): Promise<Blob> {
  const key = `${src}#${version ?? ''}`
  const hit = cache.get(key)
  if (hit) {
    cache.delete(key)
    cache.set(key, hit) // đánh dấu vừa dùng
    return hit
  }
  const promise = api.getProtectedFile(src)
  promise.catch(() => { if (cache.get(key) === promise) cache.delete(key) })
  cache.set(key, promise)
  while (cache.size > MAX_ENTRIES) cache.delete(cache.keys().next().value as string)
  return promise
}
