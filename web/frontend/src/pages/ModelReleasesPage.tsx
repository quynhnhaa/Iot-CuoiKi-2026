import { Icon } from '../components/Icon'
import { useEffect, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'

import { Alert, Badge, Card, EmptyState, Field, PageHeader, type Status } from '../components/ui'
import {
  api,
  type DeviceOtaState,
  type DeviceOtaStatus,
  type MachineStatus,
  type ModelRelease,
  type PiUpdateResult,
  type QualityGateMetrics,
  type QualityGateStatus,
  type ReleaseStatus,
  type TrainingRecognizer,
  trainingRecognizerLabel,
} from '../lib/api'
import { useAuth } from '../lib/auth'
import { formatUtcTime } from '../lib/date'
import { formatPercent } from '../lib/format'
import { useNotifications } from '../lib/notifications'
import { useToast } from '../lib/toast'

const RELEASE_BADGE: Record<ReleaseStatus, { status: Status; label: string }> = {
  draft: { status: 'neutral', label: 'Bản nháp (chờ xuất bản)' },
  published: { status: 'good', label: 'Đang xuất bản' },
  archived: { status: 'warning', label: 'Lưu trữ' },
}

const QUALITY_GATE_BADGE: Record<QualityGateStatus, { status: Status; label: string }> = {
  passed: { status: 'good', label: 'Đạt cổng' },
  failed: { status: 'critical', label: 'Chưa đạt' },
  demo: { status: 'warning', label: 'Bản Demo' },
}

const VERIFIER_LABEL: Record<string, string> = {
  validated: 'Verifier: Đạt',
  not_included: 'Verifier: Không kèm',
  missing_evaluation: 'Verifier: Thiếu đánh giá',
  incompatible: 'Verifier: Không tương thích',
}


function formatDelta(value: number | null): string {
  if (value === null || value === undefined) return ''
  const points = value * 100
  const sign = points > 0 ? '+' : ''
  return `${sign}${points.toFixed(2)} điểm %`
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

const PAGE_SIZE = 50
// Nhịp làm mới danh sách khi có máy Pi đang tải/kiểm tra bản mới.
const DEVICE_POLL_MS = 5_000

export function ModelReleasesPage() {
  const { can } = useAuth()
  const toast = useToast()
  const notifications = useNotifications()
  const [releases, setReleases] = useState<ModelRelease[]>([])
  const [hasMore, setHasMore] = useState(false)
  const [loadingMore, setLoadingMore] = useState(false)
  const [devices, setDevices] = useState<DeviceOtaStatus[]>([])
  const [machine, setMachine] = useState<MachineStatus | null>(null)
  // Vừa xuất bản / bấm "Cập nhật lại máy": hỏi Pi dày trong một lúc để thấy kết quả ngay
  // (Pi có thể xong trong 1-2 s, trước khi kịp thấy cờ "đang cập nhật").
  const [watchUntil, setWatchUntil] = useState(0)
  const [file, setFile] = useState<File | null>(null)
  const [changelog, setChangelog] = useState('')
  const [showManualUpload, setShowManualUpload] = useState(false)
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const fileInputRef = useRef<HTMLInputElement | null>(null)
  // Mo tu bang lich su train: /model-releases?release=<id> -> cuon toi va to sang dung ban do.
  const [searchParams] = useSearchParams()
  const focusId = Number(searchParams.get('release')) || null

  async function reload() {
    const [relList, devList] = await Promise.all([
      api.listModelReleases({ limit: PAGE_SIZE }),
      api.listDeviceOtaStatuses(),
    ])
    setReleases(relList)
    setHasMore(relList.length === PAGE_SIZE)
    setDevices(devList)
  }

  async function loadMore() {
    const oldestId = releases.length > 0 ? releases[releases.length - 1].id : undefined
    if (oldestId === undefined) return
    setLoadingMore(true)
    setError(null)
    try {
      const nextPage = await api.listModelReleases({ limit: PAGE_SIZE, before_id: oldestId })
      setReleases((prev) => {
        const seen = new Set(prev.map((item) => item.id))
        return [...prev, ...nextPage.filter((item) => !seen.has(item.id))]
      })
      setHasMore(nextPage.length === PAGE_SIZE)
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setLoadingMore(false)
    }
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

  // Bản nháp do máy GPU tạo sau khi train xong và trạng thái cập nhật do máy Pi báo về đều đổi
  // ở phía server; trang không tự biết nên phải hỏi lại. Chỉ làm mới trang đầu, giữ nguyên các
  // trang cũ người dùng đã bấm "xem thêm".
  const refreshing = useRef(false)
  async function refreshQuiet() {
    if (!isAdmin || refreshing.current || document.hidden) return
    refreshing.current = true
    try {
      const [fresh, devList] = await Promise.all([
        api.listModelReleases({ limit: PAGE_SIZE }),
        api.listDeviceOtaStatuses(),
      ])
      setReleases((prev) => {
        const freshById = new Map(fresh.map((item) => [item.id, item]))
        const known = new Set(prev.map((item) => item.id))
        return [
          ...fresh.filter((item) => !known.has(item.id)),
          ...prev.map((item) => freshById.get(item.id) ?? item),
        ]
      })
      setDevices(devList)
    } catch {
      // Mất mạng một nhịp thì lần sau hỏi lại; 401 đã có api.ts lo.
    } finally {
      refreshing.current = false
    }
  }

  // Có thông báo mới (vd "train xong") thì làm mới ngay, không đợi người dùng tải lại trang.
  const newestNotificationId = notifications.items[0]?.id ?? null
  const seenNotificationId = useRef<number | null | undefined>(undefined)
  useEffect(() => {
    const previous = seenNotificationId.current
    seenNotificationId.current = newestNotificationId
    if (previous === undefined || previous === newestNotificationId) return
    void refreshQuiet()
  }, [newestNotificationId])

  // Trạng thái model Pi tự báo (/api/status qua /api/machine): thấy cả kết quả mà ota_updater không
  // báo về server (không có bản mới, hoãn vì đang chạy mẻ, nạp lại lỗi). Có kết quả mới thì hiện toast.
  const lastModelResult = useRef<string | null | undefined>(undefined)
  async function loadMachine() {
    if (!isAdmin) return
    try {
      const next = await api.getMachine()
      setMachine(next)
      if (!next.online) return              // mất kết nối: giữ mốc cũ, nối lại không báo lại kết quả cũ
      const model = next.model
      const key = model?.last_at ? `${model.last_at}|${model.last_msg}` : null
      const previous = lastModelResult.current
      lastModelResult.current = key
      if (previous === undefined || key === null || key === previous) return
      const title = 'Máy đếm báo kết quả cập nhật model'
      // Đổi bản thành công: server đã có thông báo "Raspberry Pi đã nhận model mới", không báo trùng.
      if (model?.last_ok && model.last_msg.startsWith('Đã chuyển')) return
      if (model?.last_ok) toast.info(model.last_msg, { title })
      else toast.error(model?.last_msg || 'Cập nhật model không thành công', { title })
    } catch {
      setMachine(null)
    }
  }
  useEffect(() => { void loadMachine() }, [isAdmin])
  const machineUpdating = Boolean(machine?.online && machine.model?.updating)
  useEffect(() => {
    // Pi đang cập nhật hoặc vừa nhờ Pi cập nhật: hỏi nhanh để thấy kết quả ngay; bình thường hỏi thưa.
    const watching = watchUntil > Date.now()
    const timer = window.setInterval(() => { if (!document.hidden) void loadMachine() },
      machineUpdating || watching ? 2_000 : 15_000)
    const stopWatching = watching ? window.setTimeout(() => setWatchUntil(0), watchUntil - Date.now()) : undefined
    return () => {
      window.clearInterval(timer)
      window.clearTimeout(stopWatching)
    }
  }, [isAdmin, machineUpdating, watchUntil])

  // Máy Pi đang tải/kiểm tra thì hỏi lại định kỳ để thấy "Đã áp dụng".
  const hasActiveDevice = devices.some((dev) => dev.state === 'downloading' || dev.state === 'verifying')
  useEffect(() => {
    if (!hasActiveDevice) return
    const timer = window.setInterval(() => void refreshQuiet(), DEVICE_POLL_MS)
    document.addEventListener('visibilitychange', refreshQuiet)
    return () => {
      window.clearInterval(timer)
      document.removeEventListener('visibilitychange', refreshQuiet)
    }
  }, [hasActiveDevice])

  useEffect(() => {
    if (focusId === null || loading) return
    document.getElementById(`release-${focusId}`)?.scrollIntoView({ behavior: 'smooth', block: 'center' })
  }, [focusId, loading])

  async function upload() {
    if (!file) return
    setBusy(true)
    setError(null)
    try {
      const created = await api.uploadModelRelease(file, changelog)
      setFile(null)
      setChangelog('')
      if (fileInputRef.current) fileInputRef.current.value = ''
      toast.success(`Đã tải lên thủ công bản v${created.version}. Bấm "Xuất bản" để Raspberry Pi tự tải về.`)
      await reload()
    } catch (err) {
      toast.error((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function publish(release: ModelRelease) {
    const dropped = release.quality_gate.dropped_targets ?? []
    if (
      dropped.length > 0 &&
      !window.confirm(
        `Bản v${release.version} không có ${dropped.length} loại thuốc mà Raspberry Pi đang nhận diện: ${dropped.join(', ')}.\n\n` +
          'Sau khi xuất bản, máy đếm sẽ KHÔNG còn nhận diện được các loại này. Vẫn xuất bản?',
      )
    )
      return
    setBusy(true)
    setError(null)
    try {
      const published = await api.publishModelRelease(release.id, dropped.length > 0)
      notifications.refresh()
      showPiUpdate(`Đã xuất bản v${release.version}.`, published.pi_update)
      await reload()
    } catch (err) {
      toast.error((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  function showPiUpdate(prefix: string, result: PiUpdateResult | null | undefined) {
    setWatchUntil(Date.now() + 120_000)
    void loadMachine()
    const lead = prefix ? `${prefix} ` : ''
    const state = result?.state
    if (state === 'started') {
      toast.success(`${lead}Máy đếm đang tải và nạp model mới (vài phút).`)
    } else if (state === 'busy' && result?.reason === 'updating') {
      toast.info(`${lead}Máy đếm đang cập nhật bản trước; web sẽ tự báo lại khi máy cập nhật xong.`)
    } else if (state === 'busy') {
      toast.info(`${lead}Máy đếm đang bận (${result?.message}); sẽ tự cập nhật khi mẻ kết thúc.`)
    } else if (state === 'disabled') {
      toast.info(`${lead}Web chưa nối máy đếm (WEB_MACHINE_URL); Pi sẽ cập nhật khi khởi động lại.`)
    } else if (state === 'offline' && result?.retrying) {
      toast.warning(
        `${lead}Chưa kết nối được máy đếm; web sẽ thử lại trong ~10 phút. Máy tắt lâu hơn thì Pi tự cập nhật khi khởi động lại.`,
      )
    } else {
      toast.warning(
        `${lead}Không báo được máy đếm (${result?.message ?? 'không rõ'}). Bấm "Cập nhật lại máy" khi máy bật lại, hoặc khởi động lại Pi.`,
      )
    }
  }

  async function requestPiUpdate() {
    setBusy(true)
    try {
      showPiUpdate('', await api.requestPiModelUpdate())
      await reload()
    } catch (err) {
      toast.error((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function remove(release: ModelRelease) {
    const warning =
      release.status === 'archived'
        ? `\n\nBản này đã từng chạy trên máy. Xoá rồi thì không thể bấm "Quay lại bản này" về v${release.version} nữa.`
        : ''
    if (!window.confirm(`Xoá gói model v${release.version} khỏi server?${warning}`)) return
    setBusy(true)
    try {
      await api.deleteModelRelease(release.id)
      notifications.refresh()
      toast.success(`Đã xoá gói model v${release.version}.`)
      await reload()
    } catch (err) {
      toast.error((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  // Ban Pi dang chay that (co the chua kip len ban vua xuat ban): khong cho xoa.
  const runningVersions = new Set(devices.map((d) => d.current_version).filter(Boolean))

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

      <Alert variant="caution" icon="shield">
        <p>
          <strong>Phạm vi thử nghiệm đồ án:</strong> Nút <strong>Xuất bản</strong> chỉ đẩy gói model
          (cập nhật mô hình Nhận diện Recognition, giữ cố định Detector &amp; Defect) xuống Raspberry Pi
          để kiểm thử OTA và đánh giá nhận diện. Thiết bị vẫn giữ cơ chế an toàn không tự cấp phát thuốc
          thực tế khi chưa xác minh đầy đủ cổng open-set và phần cứng.
        </p>
      </Alert>

      {error && (
        <Alert variant="critical">
          <p>{error}</p>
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
            <table className="release-table">
              <thead>
                <tr>
                  <th>Phiên bản</th>
                  <th>Trạng thái</th>
                  <th>Đánh giá Recognition &amp; Chênh lệch</th>
                  <th>Dung lượng / SHA-256</th>
                  <th>Tạo lúc / Xuất bản</th>
                  <th>Ghi chú / Lý do</th>
                  <th></th>
                </tr>
              </thead>
              <tbody>
                {releases.map((rel) => {
                  const look = RELEASE_BADGE[rel.status]
                  const gate = rel.quality_gate
                  const gateLook = QUALITY_GATE_BADGE[gate.status]
                  const m = gate.metrics
                  const hasMetrics = m.accuracy !== null && m.macro_f1 !== null
                  const extraWarnings = gate.warnings.filter(
                    (item) => !item.startsWith('Xuất bản OTA chỉ phục vụ thử nghiệm đồ án'),
                  )
                  return (
                    <tr
                      key={rel.id}
                      id={`release-${rel.id}`}
                      className={rel.id === focusId ? 'row-focus' : undefined}
                    >
                      <td className="cell-strong">v{rel.version}</td>
                      <td>
                        <div className="release-status">
                          <Badge status={look.status}>{look.label}</Badge>
                          <Badge status={gateLook.status}>{gateLook.label}</Badge>
                          {gate.is_rollback && gate.publishable && <div className="hint">Cho phép rollback</div>}
                        </div>
                      </td>
                      <td className="release-eval">
                        {hasMetrics ? (
                          <div className="job-result">
                            <dl className="job-metrics">
                              <div>
                                <dt>Accuracy</dt>
                                <dd>{formatPercent(m.accuracy)}</dd>
                                {gate.delta && <DeltaChip value={gate.delta.accuracy} />}
                              </div>
                              <div>
                                <dt>Macro F1</dt>
                                <dd>{formatPercent(m.macro_f1)}</dd>
                                {gate.delta && <DeltaChip value={gate.delta.macro_f1} />}
                              </div>
                            </dl>
                            {gate.delta && (
                              <div className="job-result-foot">So với v{gate.delta.baseline_version}</div>
                            )}
                            <div className="job-result-foot">
                              <span>
                                Lớp yếu nhất{' '}
                                <strong>{m.min_per_class_label ?? '—'}</strong> {formatPercent(m.min_per_class_f1)}
                              </span>
                              <span>{VERIFIER_LABEL[m.verifier_status] ?? `Verifier: ${m.verifier_status}`}</span>
                              {m.fixed_components_compatible !== null && (
                                <span className={m.fixed_components_compatible ? undefined : 'is-bad'}>
                                  Detector/Defect: {m.fixed_components_compatible ? 'Khớp' : 'Lỗi'}
                                </span>
                              )}
                            </div>
                            <MetricDetails metrics={m} defaultOpen={rel.id === focusId} />
                            {gate.comparison_comparable === false && (
                              <div className="hint">Khác tập kiểm thử — không tính delta</div>
                            )}
                          </div>
                        ) : (
                          <span className="muted">Chưa có báo cáo đánh giá</span>
                        )}
                      </td>
                      <td className="nums">
                        <div>{formatBytes(rel.size_bytes)}</div>
                        <div className="muted">
                          <code className="tooltip" tabIndex={0} data-tooltip={rel.sha256} aria-label={`SHA-256 ${rel.sha256}`}>
                            {rel.sha256.slice(0, 12)}…
                          </code>
                        </div>
                      </td>
                      <td className="nums">
                        <div>{formatUtcTime(rel.created_at)}</div>
                        <div className="muted">{rel.uploaded_by_username ?? '—'}</div>
                        {rel.published_at && (
                          <div className="hint">
                            XB: {formatUtcTime(rel.published_at)} ({rel.published_by_username ?? '—'})
                          </div>
                        )}
                      </td>
                      <td className="release-notes">
                        <div className="job-log-cell">
                          <div className={rel.changelog ? 'job-note' : 'job-note is-empty'}>
                            {rel.changelog || 'Không có ghi chú'}
                          </div>
                          {gate.reasons.length > 0 && (
                            <div className="gate-callout is-blocking">
                              <div className="gate-callout-title">Chưa xuất bản được ({gate.reasons.length})</div>
                              <ul>
                                {gate.reasons.map((reason) => (
                                  <li key={reason}>{reason}</li>
                                ))}
                              </ul>
                            </div>
                          )}
                          {extraWarnings.length > 0 && (
                            <details className="gate-more">
                              <summary>Lưu ý ({extraWarnings.length})</summary>
                              <ul>
                                {extraWarnings.map((item) => (
                                  <li key={item}>{item}</li>
                                ))}
                              </ul>
                            </details>
                          )}
                        </div>
                      </td>
                      <td className="release-actions">
                        {rel.status !== 'published' && (
                          <div className="icon-actions">
                            <span
                              className="tooltip tip-end"
                              data-tooltip={
                                gate.publishable
                                  ? rel.status === 'archived'
                                    ? 'Quay lại bản này'
                                    : 'Xuất bản cho Raspberry Pi'
                                  : `Chưa xuất bản được: ${gate.reasons.join(' | ')}`
                              }
                            >
                              <button
                                className="btn icon-only"
                                disabled={busy || !gate.publishable}
                                aria-label={rel.status === 'archived' ? 'Quay lại bản này' : 'Xuất bản'}
                                onClick={() => void publish(rel)}
                              >
                                <Icon name={rel.status === 'archived' ? 'undo' : 'upload'} />
                              </button>
                            </span>
                            <span
                              className="tooltip tip-end"
                              data-tooltip={
                                runningVersions.has(rel.version)
                                  ? 'Raspberry Pi đang chạy bản này — đợi máy cập nhật xong rồi mới xoá'
                                  : 'Xoá gói khỏi server'
                              }
                            >
                              <button
                                className="btn danger icon-only"
                                disabled={busy || runningVersions.has(rel.version)}
                                aria-label="Xoá"
                                onClick={() => void remove(rel)}
                              >
                                <Icon name="trash" />
                              </button>
                            </span>
                          </div>
                        )}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
            {hasMore && (
              <div className="table-footer">
                <button
                  className="btn secondary sm"
                  onClick={() => void loadMore()}
                  disabled={loadingMore || busy}
                >
                  {loadingMore ? 'Đang tải thêm…' : 'Xem thêm phiên bản cũ'}
                </button>
              </div>
            )}
          </div>
        )}
      </section>

      <section className="card">
        <div className="card-header">
          <h2>Trạng thái cập nhật của Raspberry Pi</h2>
          <button
            className="btn secondary sm"
            disabled={busy}
            title="Nhờ máy đếm tải bản đang phát hành ngay (vd máy tắt lúc xuất bản)"
            onClick={() => void requestPiUpdate()}
          >
            Cập nhật lại máy
          </button>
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
                      <td className="nums">{formatUtcTime(dev.updated_at)}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
        <MachineModelPanel machine={machine} />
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

// Muc khuyen nghi cua Quality Gate (web/backend/app/config.py: quality_gate_recommended_per_class_f1).
const RECOMMENDED_PER_CLASS_F1 = 0.75

/** Chênh lệch so với bản đang phát hành: xanh khi tăng, đỏ khi giảm (kèm dấu +/−, không chỉ dựa vào màu). */
function DeltaChip({ value }: { value: number | null | undefined }) {
  if (value === null || value === undefined) return null
  const tone = value > 0 ? 'is-up' : value < 0 ? 'is-down' : ''
  return <span className={`delta-chip ${tone}`}>{formatDelta(value)}</span>
}

function MetricDetails({ metrics, defaultOpen }: { metrics: QualityGateMetrics; defaultOpen: boolean }) {
  const rows = Object.entries(metrics.per_class_f1).sort((a, b) => a[1] - b[1])
  if (rows.length === 0) return null
  return (
    <details className="metric-details" open={defaultOpen}>
      <summary>
        Chi tiết
        {metrics.recognizer ? ` · ${trainingRecognizerLabel(metrics.recognizer as TrainingRecognizer)}` : ''}
        {metrics.sample_count !== null ? ` · ${metrics.sample_count} mẫu` : ''}
      </summary>
      {metrics.dataset_id && <div className="muted">Tập đánh giá: {metrics.dataset_id}</div>}
      <table className="metric-table">
        <thead>
          <tr>
            <th>Lớp thuốc</th>
            <th>F1</th>
            <th>Số mẫu</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([cls, f1]) => (
            <tr key={cls} className={f1 < RECOMMENDED_PER_CLASS_F1 ? 'metric-weak' : undefined}>
              <td>{cls}</td>
              <td>{formatPercent(f1)}</td>
              <td>{metrics.per_class_support[cls] ?? '—'}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </details>
  )
}


/** Model trên máy đếm theo lời Pi tự báo (khác bảng trên: bảng là báo cáo của ota_updater gửi server). */
function MachineModelPanel({ machine }: { machine: MachineStatus | null }) {
  if (!machine || !machine.enabled) return null
  if (!machine.online) {
    return <div className="machine-model">
      <div className="machine-model-head"><strong>Máy đếm báo trực tiếp</strong><Badge status="neutral">Không kết nối</Badge></div>
      <p className="hint">{machine.message ?? 'Không hỏi được máy đếm.'}</p>
    </div>
  }
  const model = machine.model
  if (!model) return null
  const result: { status: Status; label: string } = model.updating
    ? { status: 'warning', label: 'Đang cập nhật…' }
    : model.last_ok === null ? { status: 'neutral', label: 'Chưa cập nhật lần nào' }
    : model.last_ok ? { status: 'good', label: 'Thành công' } : { status: 'critical', label: 'Lỗi' }
  const onDisk = model.version ? `v${model.version}` : 'bundle chép tay'
  // Pi cũ không gửi `loaded`: chỉ biết chắc khi có số phiên bản.
  const loaded = model.loaded === undefined
    ? (model.loaded_version ? `v${model.loaded_version}` : null)
    : !model.loaded ? 'chưa nạp (nạp khi chạy mẻ / bật predict)'
    : model.loaded_version ? `v${model.loaded_version}` : 'bundle chép tay'
  return <div className="machine-model">
    <div className="machine-model-head"><strong>Máy đếm báo trực tiếp</strong><Badge status={result.status}>{result.label}</Badge></div>
    <dl className="meta-grid">
      <div><dt>Model trên máy</dt><dd className="nums">{onDisk}</dd></div>
      {loaded && <div><dt>Model đang dùng (đã nạp)</dt><dd className="nums">{loaded}</dd></div>}
      <div><dt>Lần cập nhật gần nhất</dt><dd>{model.last_msg || '—'}{model.last_at ? <span className="hint"> · {model.last_at}</span> : null}</dd></div>
    </dl>
  </div>
}
