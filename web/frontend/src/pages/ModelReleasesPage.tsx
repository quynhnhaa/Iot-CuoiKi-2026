import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'

import { Alert, Badge, Card, EmptyState, Field, PageHeader, type Status } from '../components/ui'
import { api, type DeviceOtaState, type DeviceOtaStatus, type ModelRelease, type ReleaseStatus } from '../lib/api'
import { useAuth } from '../lib/auth'

const RELEASE_BADGE: Record<ReleaseStatus, { status: Status; label: string }> = {
  draft: { status: 'neutral', label: 'Bản nháp (chờ xuất bản)' },
  published: { status: 'good', label: 'Đang xuất bản' },
  archived: { status: 'warning', label: 'Lưu trữ' },
}

const DEVICE_STATE_BADGE: Record<DeviceOtaState, { status: Status; label: string }> = {
  idle: { status: 'neutral', label: 'Chờ' },
  downloading: { status: 'warning', label: 'Đang tải' },
  verifying: { status: 'warning', label: 'Đang kiểm tra' },
  applied: { status: 'good', label: 'Đã áp dụng' },
  rolled_back: { status: 'serious', label: 'Đã rollback' },
  failed: { status: 'critical', label: 'Lỗi' },
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

function formatTime(iso: string | null): string {
  if (!iso) return '—'
  return new Date(iso).toLocaleString('vi-VN')
}

export function ModelReleasesPage() {
  const { can } = useAuth()
  const [releases, setReleases] = useState<ModelRelease[]>([])
  const [devices, setDevices] = useState<DeviceOtaStatus[]>([])
  const [file, setFile] = useState<File | null>(null)
  const [changelog, setChangelog] = useState('')
  const [showManualUpload, setShowManualUpload] = useState(false)
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  async function reload() {
    const [relList, devList] = await Promise.all([
      api.listModelReleases(),
      api.listDeviceOtaStatuses(),
    ])
    setReleases(relList)
    setDevices(devList)
  }

  const isAdmin = can('admin')

  useEffect(() => {
    if (!isAdmin) {
      setLoading(false)
      return
    }
    reload()
      .catch((err: Error) => setError(err.message))
      .finally(() => setLoading(false))
  }, [isAdmin])

  async function upload() {
    if (!file) return
    setBusy(true)
    setError(null)
    setNotice(null)
    try {
      const created = await api.uploadModelRelease(file, changelog)
      setFile(null)
      setChangelog('')
      if (fileInputRef.current) fileInputRef.current.value = ''
      setNotice(`Đã tải lên thủ công bản v${created.version}. Bấm "Xuất bản" để Raspberry Pi tự tải về.`)
      await reload()
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function publish(release: ModelRelease) {
    setBusy(true)
    setError(null)
    setNotice(null)
    try {
      await api.publishModelRelease(release.id)
      setNotice(`Đã xuất bản v${release.version}. Các máy Raspberry Pi sẽ tự tải về ở chu kỳ kiểm tra kế tiếp.`)
      await reload()
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  if (!can('admin')) {
    return (
      <Alert variant="caution">
        <p>Chỉ quản trị viên mới có quyền quản lý và xuất bản phiên bản model AI.</p>
      </Alert>
    )
  }

  return (
    <div className="stack">
      <PageHeader
        title="Phiên bản AI (OTA tự động)"
        description="Các gói model do máy GPU tự động train và gửi về từ mục Mẫu chuẩn sẽ hiển thị tại đây. Bấm Xuất bản để Raspberry Pi tự tải và cập nhật không cần SSH."
        actions={
          <div className="actions">
            <Link className="btn" to="/targets">
              Gửi lệnh Train tự động
            </Link>
            <button className="btn secondary" onClick={() => void reload()} disabled={busy}>
              Làm mới
            </button>
          </div>
        }
      />

      {error && (
        <Alert variant="critical">
          <p>{error}</p>
        </Alert>
      )}
      {notice && (
        <Alert variant="info">
          <p>{notice}</p>
        </Alert>
      )}

      <section className="card">
        <div className="card-header">
          <h2>Danh sách phiên bản model (từ máy GPU tự động gửi về)</h2>
        </div>
        {loading ? (
          <div className="empty">
            <span className="spinner" />
          </div>
        ) : releases.length === 0 ? (
          <EmptyState icon="layers" title="Chưa có phiên bản model nào">
            Vào mục <strong>Mẫu chuẩn</strong> tải ảnh mẫu và bấm <strong>Gửi lệnh Train</strong> — máy GPU sẽ tự động huấn luyện, đóng gói và gửi bản mới về đây.
          </EmptyState>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Phiên bản</th>
                  <th>Trạng thái</th>
                  <th>Dung lượng</th>
                  <th>SHA-256</th>
                  <th>Tạo lúc / Nguồn</th>
                  <th>Xuất bản</th>
                  <th>Ghi chú</th>
                  <th></th>
                </tr>
              </thead>
              <tbody>
                {releases.map((rel) => {
                  const look = RELEASE_BADGE[rel.status]
                  return (
                    <tr key={rel.id}>
                      <td className="cell-strong">v{rel.version}</td>
                      <td>
                        <Badge status={look.status}>{look.label}</Badge>
                      </td>
                      <td className="nums">{formatBytes(rel.size_bytes)}</td>
                      <td className="nums" title={rel.sha256}>
                        <code>{rel.sha256.slice(0, 12)}…</code>
                      </td>
                      <td className="nums">
                        <div>{formatTime(rel.created_at)}</div>
                        <div className="muted">{rel.uploaded_by_username ?? '—'}</div>
                      </td>
                      <td className="nums">
                        {rel.published_at ? (
                          <>
                            <div>{formatTime(rel.published_at)}</div>
                            <div className="muted">{rel.published_by_username ?? '—'}</div>
                          </>
                        ) : (
                          '—'
                        )}
                      </td>
                      <td className="cell-reason">{rel.changelog ?? '—'}</td>
                      <td>
                        {rel.status !== 'published' && (
                          <button
                            className="btn secondary"
                            disabled={busy}
                            onClick={() => void publish(rel)}
                          >
                            {rel.status === 'archived' ? 'Quay lại bản này' : 'Xuất bản'}
                          </button>
                        )}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="card">
        <div className="card-header">
          <h2>Trạng thái cập nhật của Raspberry Pi</h2>
        </div>
        {loading ? (
          <div className="empty">
            <span className="spinner" />
          </div>
        ) : devices.length === 0 ? (
          <EmptyState icon="shield" title="Chưa có tài khoản thiết bị nào">
            Tạo tài khoản vai trò "Thiết bị" (machine) ở mục Tài khoản để cấp API key cho Raspberry Pi.
          </EmptyState>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Thiết bị</th>
                  <th>Đang chạy</th>
                  <th>Mục tiêu</th>
                  <th>Trạng thái OTA</th>
                  <th>Lỗi gần nhất</th>
                  <th>Cập nhật lúc</th>
                </tr>
              </thead>
              <tbody>
                {devices.map((dev) => {
                  const look = DEVICE_STATE_BADGE[dev.state]
                  return (
                    <tr key={dev.machine_user_id}>
                      <td className="cell-strong">{dev.machine_username}</td>
                      <td className="nums">{dev.current_version ? `v${dev.current_version}` : '—'}</td>
                      <td className="nums">{dev.target_version ? `v${dev.target_version}` : '—'}</td>
                      <td>
                        <Badge status={look.status}>{look.label}</Badge>
                      </td>
                      <td className="cell-reason">{dev.last_error ?? '—'}</td>
                      <td className="nums">{formatTime(dev.updated_at)}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <Card
        title="Tải lên gói .tar.gz thủ công (tùy chọn dự phòng)"
        actions={
          <button
            className="btn secondary"
            onClick={() => setShowManualUpload((open) => !open)}
          >
            {showManualUpload ? 'Thu gọn' : 'Mở tải lên thủ công'}
          </button>
        }
      >
        {!showManualUpload ? (
          <p className="muted">
            Bình thường bạn không cần dùng mục này vì máy GPU tự động gửi bản mới về sau khi train xong. Chỉ mở khi bạn tự train ngoài hệ thống (ví dụ trên Google Colab) và muốn nạp tay tệp <code>.tar.gz</code>.
          </p>
        ) : (
          <>
            <div className="field-grid">
              <Field
                label="Tệp gói model (.tar.gz)"
                hint="Đóng gói bằng model/scripts/package_model_bundle.py (bắt buộc có manifest.json)."
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".tar.gz,.tgz,application/gzip"
                  onChange={(e) => setFile(e.target.files?.[0] ?? null)}
                />
              </Field>
              <Field label="Ghi chú thay đổi">
                <input
                  value={changelog}
                  placeholder="Ví dụ: Bổ sung mẫu thuốc MC-107, tối ưu ONNX"
                  onChange={(e) => setChangelog(e.target.value)}
                />
              </Field>
            </div>
            <div className="actions">
              <button className="btn" onClick={() => void upload()} disabled={!file || busy}>
                {busy ? 'Đang xử lý…' : 'Tải lên gói model'}
              </button>
            </div>
          </>
        )}
      </Card>
    </div>
  )
}
