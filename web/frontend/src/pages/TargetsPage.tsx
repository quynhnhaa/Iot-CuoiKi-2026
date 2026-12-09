import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { Icon } from '../components/Icon'
import { ManageImagesDialog } from '../components/ManageImagesDialog'
import { TargetThumb } from '../components/TargetThumb'
import { TrainTargetsDialog } from '../components/TrainTargetsDialog'

import { Alert, Badge, Card, EmptyState, Field, PageHeader, type Status } from '../components/ui'
import {
  api,
  targetLabel,
  TRAINING_RECOGNIZERS,
  trainingRecognizerLabel,
  type Target,
  type TrainingJob,
  type TrainingJobRelease,
  type TrainingJobStatus,
  type TrainingRecognizer,
} from '../lib/api'
import { RoleGate, useAuth } from '../lib/auth'
import { formatUtcTime, parseUtcDate } from '../lib/date'
import { formatPercent } from '../lib/format'
import { useNotifications } from '../lib/notifications'
import { useToast } from '../lib/toast'

const EMPTY_FORM = { code: '', name: '', recognition_label: '', note: '' }

const JOB_STATUS_BADGE: Record<TrainingJobStatus, { status: Status; label: string }> = {
  pending: { status: 'neutral', label: 'Chờ máy GPU' },
  running: { status: 'warning', label: 'Đang train' },
  done: { status: 'good', label: 'Hoàn thành' },
  failed: { status: 'critical', label: 'Lỗi' },
  cancelled: { status: 'neutral', label: 'Đã hủy' },
}

const STALE_PENDING_MINUTES = 5
const STALE_RUNNING_MINUTES = 5
const JOB_PAGE_SIZE = 50
// Nhịp làm mới danh sách yêu cầu train khi còn yêu cầu chưa xong.
const JOB_POLL_MS = 5_000

function isStalePending(job: TrainingJob): boolean {
  if (job.status !== 'pending') return false
  const ageMs = Date.now() - parseUtcDate(job.created_at).getTime()
  return ageMs > STALE_PENDING_MINUTES * 60 * 1000
}

function isStaleRunning(job: TrainingJob): boolean {
  if (job.status !== 'running') return false
  const refIso = job.last_seen_at ?? job.started_at ?? job.created_at
  const ageMs = Date.now() - parseUtcDate(refIso).getTime()
  return ageMs > STALE_RUNNING_MINUTES * 60 * 1000
}

export function TargetsPage() {
  const { can } = useAuth()
  const toast = useToast()
  const notifications = useNotifications()
  const [targets, setTargets] = useState<Target[]>([])
  const [jobs, setJobs] = useState<TrainingJob[]>([])
  const [hasMoreJobs, setHasMoreJobs] = useState(false)
  const [loadingMoreJobs, setLoadingMoreJobs] = useState(false)
  const [logView, setLogView] = useState<{ job: TrainingJob; log: string; loading: boolean } | null>(null)
  const [form, setForm] = useState(EMPTY_FORM)
  const [images, setImages] = useState<File[]>([])
  const [trainVersion, setTrainVersion] = useState('')
  // Gợi ý số tiếp theo: tăng số cuối của phiên bản lớn nhất đã từng train (server vẫn kiểm lại).
  const suggestedVersion = nextVersion(jobs.map((job) => job.target_version))
  const [trainNote, setTrainNote] = useState('')
  const [trainRecognizer, setTrainRecognizer] = useState<TrainingRecognizer>('dinov2_small')
  const [trainDialogOpen, setTrainDialogOpen] = useState(false)
  const [manageTarget, setManageTarget] = useState<Target | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const imageInputRef = useRef<HTMLInputElement | null>(null)

  async function reload() {
    const isAdmin = can('admin')
    const [targetList, jobList] = await Promise.all([
      api.listTargets(),
      isAdmin ? api.listTrainingJobs({ limit: JOB_PAGE_SIZE }) : Promise.resolve([]),
    ])
    setTargets(targetList)
    setJobs(jobList)
    setHasMoreJobs(isAdmin && jobList.length === JOB_PAGE_SIZE)
  }

  async function loadMoreJobs() {
    const oldestId = jobs.length > 0 ? jobs[jobs.length - 1].id : undefined
    if (oldestId === undefined) return
    setLoadingMoreJobs(true)
    setError(null)
    try {
      const nextPage = await api.listTrainingJobs({ limit: JOB_PAGE_SIZE, before_id: oldestId })
      setJobs((prev) => {
        const seen = new Set(prev.map((item) => item.id))
        return [...prev, ...nextPage.filter((item) => !seen.has(item.id))]
      })
      setHasMoreJobs(nextPage.length === JOB_PAGE_SIZE)
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setLoadingMoreJobs(false)
    }
  }

  useEffect(() => {
    reload()
      .catch((err: Error) => setError(err.message))
      .finally(() => setLoading(false))
  }, [])

  // Trạng thái yêu cầu train do máy GPU đổi, trang không tự biết (toast chỉ là thông báo).
  // Còn yêu cầu chờ/đang train thì hỏi lại định kỳ để chuyển sang "Hoàn thành" mà không cần tải lại trang.
  const hasActiveJob = jobs.some((job) => job.status === 'pending' || job.status === 'running')
  useEffect(() => {
    if (!hasActiveJob) return
    let inFlight = false
    async function refreshJobs() {
      if (inFlight || document.hidden) return
      inFlight = true
      try {
        const fresh = await api.listTrainingJobs({ limit: JOB_PAGE_SIZE })
        // Chỉ cập nhật trang đầu, giữ nguyên các trang cũ người dùng đã bấm "tải thêm".
        setJobs((prev) => {
          const freshById = new Map(fresh.map((job) => [job.id, job]))
          const known = new Set(prev.map((job) => job.id))
          return [
            ...fresh.filter((job) => !known.has(job.id)),
            ...prev.map((job) => freshById.get(job.id) ?? job),
          ]
        })
      } catch {
        // Mất mạng một nhịp thì nhịp sau hỏi lại; 401 đã có api.ts lo.
      } finally {
        inFlight = false
      }
    }
    const timer = window.setInterval(() => void refreshJobs(), JOB_POLL_MS)
    document.addEventListener('visibilitychange', refreshJobs)
    return () => {
      window.clearInterval(timer)
      document.removeEventListener('visibilitychange', refreshJobs)
    }
  }, [hasActiveJob])

  // Lý do chưa cho bấm "Thêm mẫu" (null = đủ). Khớp kiểm tra của server (app/schemas/target.py).
  const targetFormProblem =
    !form.code.trim() ? 'Chưa nhập Mã.'
      : !form.name.trim() ? 'Chưa nhập Tên.'
        : images.length === 0 ? 'Chưa chọn ảnh mẫu.'
          : images.length < 2 ? `Cần ít nhất 2 ảnh mẫu (đang chọn ${images.length}).`
            : images.length > 50 ? `Tối đa 50 ảnh mỗi lần (đang chọn ${images.length}).`
              : null

  async function submitTarget() {
    if (targetFormProblem) return
    const fields = {
      code: form.code.trim(),
      name: form.name.trim(),
      recognition_label: form.recognition_label.trim() || null,
      note: form.note.trim() || null,
    }
    setBusy(true)
    setError(null)
    try {
      // Web chưa có chỗ bổ sung ảnh sau, nên ảnh mẫu bắt buộc ngay lúc tạo mẫu.
      await api.createTargetWithImages({ ...fields, images })
      toast.success(`Đã thêm mẫu "${fields.code}" kèm ${images.length} ảnh mẫu để phục vụ train.`)
      setForm(EMPTY_FORM)
      setImages([])
      if (imageInputRef.current) imageInputRef.current.value = ''
      await reload()
    } catch (err) {
      toast.error((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  /** Gọi từ popup chọn thuốc. Lỗi thì ném lại để popup hiện và giữ lựa chọn. */
  async function submitTrainJob(targetIds: number[]) {
    const created = await api.createTrainingJob({
      target_version: trainVersion.trim(),
      note: trainNote.trim() || null,
      recognizer: trainRecognizer,
      target_ids: targetIds,
    })
    setTrainDialogOpen(false)
    setTrainVersion('')
    setTrainNote('')
    notifications.refresh()
    toast.success(
      `Đã tạo yêu cầu train #${created.id} (v${created.target_version}, ${targetIds.length} loại thuốc). Máy GPU chạy train_worker.py sẽ tự động tải ảnh về, train và gửi gói .tar.gz trở lại.`,
    )
    reload().catch((err: Error) => setError(err.message))
  }

  async function cancelTrainJob(job: TrainingJob) {
    setBusy(true)
    setError(null)
    try {
      const updated = await api.cancelTrainingJob(job.id)
      notifications.refresh()
      toast.success(`Đã hủy yêu cầu train #${updated.id} (v${updated.target_version}).`)
      await reload()
    } catch (err) {
      toast.error((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function openJobLog(job: TrainingJob) {
    // Danh sách chỉ giữ phần đuôi nhật ký: bị cắt thì tải bản đầy đủ khi mở popup.
    setLogView({ job, log: job.log ?? '', loading: job.log_truncated })
    if (!job.log_truncated) return
    try {
      const detail = await api.getTrainingJob(job.id)
      setLogView((prev) => (prev?.job.id === job.id ? { job, log: detail.log ?? '', loading: false } : prev))
    } catch (err) {
      setLogView((prev) => (prev?.job.id === job.id ? { ...prev, loading: false } : prev))
      toast.error((err as Error).message)
    }
  }

  return (
    <div className="stack">
      {logView && <JobLogDialog view={logView} onClose={() => setLogView(null)} />}
      {manageTarget && (
        <ManageImagesDialog
          target={manageTarget}
          onChanged={(updated) => {
            setTargets((prev) => prev.map((t) => (t.id === updated.id ? updated : t)))
            setManageTarget(updated)
          }}
          onClose={() => setManageTarget(null)}
        />
      )}
      {trainDialogOpen && (
        <TrainTargetsDialog
          targets={targets}
          version={trainVersion.trim()}
          recognizerLabel={trainingRecognizerLabel(trainRecognizer)}
          onSubmit={submitTrainJob}
          onClose={() => setTrainDialogOpen(false)}
        />
      )}
      <PageHeader
        title="Mẫu chuẩn"
        description="Loại viên mà một mẻ đếm đối chiếu từng viên với nó; có thể tải ảnh mẫu để máy GPU train lại."
      />

      {error && (
        <Alert variant="critical">
          <p>{error}</p>
        </Alert>
      )}

      <RoleGate roles={['admin']}>
        <Card
          title="Thêm mẫu chuẩn"
          actions={<span className="hint required-note"><span className="field-required">*</span> là thông tin bắt buộc</span>}
        >
          <div className="field-grid target-form-grid">
            <Field label="Mã" required>
              <input
                required
                maxLength={64}
                value={form.code}
                placeholder="KEO-TRANG-TRON"
                onChange={(e) => setForm({ ...form, code: e.target.value })}
              />
            </Field>
            <Field label="Tên" required>
              <input
                required
                maxLength={255}
                value={form.name}
                placeholder="Viên mô phỏng trắng tròn"
                onChange={(e) => setForm({ ...form, name: e.target.value })}
              />
            </Field>
            <Field
              label="Nhãn nhận diện của nhánh AI"
              hint="Tên lớp model học cho loại thuốc này. Để trống thì dùng Mã."
            >
              <input
                maxLength={64}
                value={form.recognition_label}
                placeholder={form.code.trim() || 'ví dụ haxium40'}
                onChange={(e) => setForm({ ...form, recognition_label: e.target.value })}
              />
            </Field>
            <Field label="Ghi chú" hint="Không bắt buộc.">
              <input
                value={form.note}
                onChange={(e) => setForm({ ...form, note: e.target.value })}
              />
            </Field>
            <Field
              label="Ảnh mẫu"
              required
              className="span-2"
              hint={images.length > 0
                ? `Đã chọn ${images.length} ảnh. Cần từ 2 đến 50 ảnh.`
                : 'Từ 2 đến 50 ảnh JPG/PNG/WebP, chụp nhiều góc/mặt của viên thuốc. Sau khi thêm vẫn bổ sung hoặc xoá ảnh được bằng nút ảnh ở cuối mỗi hàng trong danh sách.'}
            >
              <input
                ref={imageInputRef}
                type="file"
                required
                accept="image/jpeg,image/png,image/webp"
                multiple
                onChange={(e) => setImages(Array.from(e.target.files ?? []))}
              />
            </Field>
          </div>
          <div className="form-footer">
            <button
              className="btn"
              onClick={() => void submitTarget()}
              disabled={targetFormProblem !== null || busy}
            >
              {images.length >= 2 ? `Thêm mẫu kèm ${images.length} ảnh` : 'Thêm mẫu chuẩn'}
            </button>
            {targetFormProblem && <span className="form-problem" role="status">{targetFormProblem}</span>}
          </div>
        </Card>

        <Card title="Gửi yêu cầu Train cho máy GPU">
          <div className="field-grid">
            <Field
              label="Phiên bản model mới"
              required
              hint={
                <>
                  Không dùng lại số đã từng train, kể cả gói đã xoá (Raspberry Pi chỉ so số phiên bản).{' '}
                  <button type="button" className="link-button" onClick={() => setTrainVersion(suggestedVersion)}>
                    Dùng {suggestedVersion}
                  </button>
                </>
              }
            >
              <input
                required
                value={trainVersion}
                placeholder={suggestedVersion}
                onChange={(e) => setTrainVersion(e.target.value)}
              />
            </Field>
            <Field
              label="Model nhận diện"
              hint={TRAINING_RECOGNIZERS.find((item) => item.value === trainRecognizer)?.hint}
            >
              <select
                value={trainRecognizer}
                onChange={(e) => setTrainRecognizer(e.target.value as TrainingRecognizer)}
              >
                {TRAINING_RECOGNIZERS.map((item) => (
                  <option key={item.value} value={item.value}>
                    {item.label}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Ghi chú yêu cầu train">
              <input
                value={trainNote}
                placeholder="Ví dụ: Bổ sung mẫu thuốc mới vừa chụp"
                onChange={(e) => setTrainNote(e.target.value)}
              />
            </Field>
          </div>
          <div className="actions">
            <button
              className="btn"
              onClick={() => setTrainDialogOpen(true)}
              disabled={!trainVersion.trim() || busy}
              title={trainVersion.trim() ? undefined : 'Nhập phiên bản model mới trước'}
            >
              Chọn thuốc &amp; train…
            </button>
            <button className="btn secondary" onClick={() => void reload()} disabled={busy}>
              Làm mới trạng thái
            </button>
          </div>
        </Card>
      </RoleGate>

      <section className="card">
        <div className="card-header">
          <h2>Danh sách mẫu chuẩn</h2>
        </div>
        {loading ? (
          <div className="empty">
            <span className="spinner" />
          </div>
        ) : targets.length === 0 ? (
          <EmptyState icon="targets" title="Chưa có mẫu chuẩn nào">
            Quản trị viên thêm mẫu chuẩn trước khi vận hành tạo mẻ đếm.
          </EmptyState>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Ảnh</th>
                  <th>Mã</th>
                  <th>Tên</th>
                  <th>Nhãn AI</th>
                  <th>Ghi chú</th>
                  {can('admin') && <th></th>}
                </tr>
              </thead>
              <tbody>
                {targets.map((target) => (
                  <tr key={target.id}>
                    <td className="target-thumb-cell"><TargetThumb target={target} /></td>
                    <td className="cell-strong">{target.code}</td>
                    <td>{target.name}</td>
                    <td className="nums">
                      {targetLabel(target)}
                      {!target.recognition_label?.trim() && <span className="muted"> (theo Mã)</span>}
                    </td>
                    <td className="cell-reason">{target.note ?? '—'}</td>
                    {can('admin') && (
                      <td className="row-actions-cell">
                        <button
                          type="button"
                          className="btn secondary sm"
                          onClick={() => setManageTarget(target)}
                          aria-label={`Sửa ảnh mẫu ${target.code}`}
                          title="Thêm hoặc xoá ảnh mẫu"
                        >
                          <Icon name="images" size={16} />
                          Sửa ảnh
                        </button>
                      </td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <RoleGate roles={['admin']}>
        <section className="card">
          <div className="card-header">
            <h2>Lịch sử yêu cầu Train</h2>
          </div>
          {jobs.some(isStalePending) && (
            <Alert variant="caution">
              <p>
                Có yêu cầu train đã chờ hơn {STALE_PENDING_MINUTES} phút chưa được nhận — hãy kiểm tra xem
                máy GPU đã bật <code>train_worker.py</code> (dùng API key vai trò{' '}
                <strong>Máy train GPU</strong>) hay chưa.
              </p>
            </Alert>
          )}
          {jobs.some(isStaleRunning) && (
            <Alert variant="caution">
              <p>
                Có yêu cầu đang ở trạng thái <strong>Đang train</strong> nhưng không nhận được tín hiệu
                sống từ máy GPU hơn {STALE_RUNNING_MINUTES} phút — nếu máy GPU bị tắt hoặc mất kết nối,
                bạn có thể bấm <strong>Hủy</strong> để giải phóng phiên bản.
              </p>
            </Alert>
          )}
          {jobs.length === 0 ? (
            <EmptyState icon="layers" title="Chưa có yêu cầu train nào">
              Sau khi có ảnh mẫu của ít nhất 2 loại thuốc, bấm "Chọn thuốc & train…" để máy GPU lấy ảnh về huấn luyện.
            </EmptyState>
          ) : (
            <div className="table-wrap">
              <table className="release-table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Phiên bản</th>
                    <th>Model</th>
                    <th>Trạng thái</th>
                    <th>Kết quả</th>
                    <th>Ghi chú / Nhật ký</th>
                    <th>Tạo lúc</th>
                    <th>Xong lúc</th>
                    <th></th>
                  </tr>
                </thead>
                <tbody>
                  {jobs.map((job) => {
                    const look = JOB_STATUS_BADGE[job.status]
                    return (
                      <tr key={job.id}>
                        <td className="nums">#{job.id}</td>
                        <td className="cell-strong">v{job.target_version}</td>
                        <td className="job-model">
                          {trainingRecognizerLabel(job.recognizer)}
                          <JobTargets job={job} />
                        </td>
                        <td>
                          <Badge status={isStaleRunning(job) ? 'serious' : look.status}>
                            {isStaleRunning(job) ? 'Mất tín hiệu GPU' : look.label}
                          </Badge>
                        </td>
                        <td className="nums">
                          <JobResult job={job} />
                        </td>
                        <td className="release-notes">
                          <JobLog job={job} onOpen={() => void openJobLog(job)} />
                        </td>
                        <td className="nums">{formatUtcTime(job.created_at)}</td>
                        <td className="nums">{formatUtcTime(job.finished_at)}</td>
                        <td className="release-actions">
                          <div className="icon-actions">
                            {job.status === 'done' && job.release_id && (
                              <span className="tooltip tip-end" data-tooltip="Xem & xuất bản bản này">
                                <Link
                                  className="btn icon-only"
                                  to={`/model-releases?release=${job.release_id}`}
                                  aria-label="Xem và xuất bản"
                                >
                                  <Icon name="upload" />
                                </Link>
                              </span>
                            )}
                            {(job.status === 'pending' || job.status === 'running') && (
                              <span className="tooltip tip-end" data-tooltip="Huỷ yêu cầu train">
                                <button
                                  className="btn danger icon-only"
                                  disabled={busy}
                                  aria-label="Huỷ yêu cầu train"
                                  onClick={() => void cancelTrainJob(job)}
                                >
                                  <Icon name="close" />
                                </button>
                              </span>
                            )}
                          </div>
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
              {hasMoreJobs && (
                <div className="table-footer">
                  <button
                    className="btn secondary sm"
                    onClick={() => void loadMoreJobs()}
                    disabled={loadingMoreJobs || busy}
                  >
                    {loadingMoreJobs ? 'Đang tải thêm…' : 'Xem thêm yêu cầu cũ'}
                  </button>
                </div>
              )}
            </div>
          )}
        </section>
      </RoleGate>
    </div>
  )
}

function gateLook(release: TrainingJobRelease): { status: Status; label: string } {
  if (release.gate_status === 'demo') return { status: 'warning', label: 'Bản Demo' }
  if (!release.publishable) return { status: 'critical', label: 'Bị chặn' }
  if (release.warning_count > 0) return { status: 'warning', label: `Cảnh báo (${release.warning_count})` }
  return { status: 'good', label: 'Đạt' }
}

/** Thời gian chạy job (bắt đầu -> xong), dạng "33 giây" / "4 phút 10 giây". */
function jobDuration(job: TrainingJob): string | null {
  if (!job.started_at || !job.finished_at) return null
  const start = parseUtcDate(job.started_at)
  const end = parseUtcDate(job.finished_at)
  if (!start || !end) return null
  const seconds = Math.max(0, Math.round((end.getTime() - start.getTime()) / 1000))
  if (seconds < 60) return `${seconds} giây`
  const minutes = Math.floor(seconds / 60)
  return seconds % 60 ? `${minutes} phút ${seconds % 60} giây` : `${minutes} phút`
}

/** Ô nhật ký: ghi chú làm tiêu đề, dòng trạng thái ngắn, lỗi nổi bật; nhật ký đầy đủ mở popup. */
function JobLog({ job, onOpen }: { job: TrainingJob; onOpen: () => void }) {
  const lines = (job.log ?? '').split('\n').map((line) => line.trim()).filter(Boolean)
  const last = lines.length > 0 ? lines[lines.length - 1] : null
  const duration = jobDuration(job)
  if (!job.note && !last) return <span className="muted">—</span>
  return (
    <div className="job-log-cell">
      <div className={job.note ? 'job-note' : 'job-note is-empty'}>{job.note || 'Không có ghi chú'}</div>
      {job.status === 'failed' && last ? (
        <div className="job-error" role="note">
          {last}
        </div>
      ) : (
        <div className="job-meta">
          {job.status === 'done' && <span>Train xong{duration ? ` sau ${duration}` : ''}</span>}
          {job.status === 'running' && <span>Đang train…</span>}
          {job.status === 'pending' && <span>Đang chờ máy GPU</span>}
        </div>
      )}
      {lines.length > 0 && (
        <button type="button" className="job-log-open" onClick={onOpen}>
          Xem nhật ký
          <span aria-hidden="true">→</span>
        </button>
      )}
    </div>
  )
}

/** Popup nhật ký train đầy đủ (dialog gốc của trình duyệt: Esc / bấm nền / nút Đóng để tắt). */
function JobLogDialog({
  view,
  onClose,
}: {
  view: { job: TrainingJob; log: string; loading: boolean }
  onClose: () => void
}) {
  const ref = useRef<HTMLDialogElement | null>(null)
  useEffect(() => {
    ref.current?.showModal()
  }, [])
  return (
    <dialog
      ref={ref}
      className="log-dialog"
      onClose={onClose}
      onClick={(event) => {
        if (event.target === ref.current) ref.current?.close()
      }}
    >
      <div className="log-dialog-head">
        <div>
          <div className="log-dialog-title">
            Nhật ký train #{view.job.id} · v{view.job.target_version}
          </div>
          {view.job.note && <div className="hint">{view.job.note}</div>}
        </div>
        <button type="button" className="btn secondary sm" onClick={() => ref.current?.close()}>
          Đóng
        </button>
      </div>
      <pre className="log-dialog-body">{view.loading ? 'Đang tải nhật ký đầy đủ...' : view.log || '—'}</pre>
    </dialog>
  )
}

/** Các loại thuốc của job, nói đúng cả khi danh sách hỏng hoặc có loại đã bị xoá. */
function JobTargets({ job }: { job: TrainingJob }) {
  if (job.targets === null) return <div className="job-targets">Mọi loại thuốc</div>
  if (job.targets_unreadable) return <div className="job-targets is-warning">Không đọc được danh sách thuốc</div>
  const missing = job.missing_target_count
  return (
    <div className="job-targets" title={job.targets.map((t) => `${t.code} (nhãn ${t.label})`).join(', ')}>
      {job.targets.map((t) => t.code).join(', ')}
      {missing > 0 && (
        <span className="is-warning">
          {job.targets.length > 0 ? ' · ' : ''}
          {missing} loại đã bị xoá
        </span>
      )}
    </div>
  )
}

function JobResult({ job }: { job: TrainingJob }) {
  const release = job.release
  if (!release) return <span className="muted">{job.status === 'done' ? 'Gói đã xoá' : '—'}</span>
  const look = gateLook(release)
  return (
    <div className="job-result">
      <div className="job-result-head">
        <Badge status={look.status}>{look.label}</Badge>
        {release.status === 'published' && <span className="job-chip is-live">Đang chạy trên Pi</span>}
      </div>
      {release.accuracy !== null && (
        <dl className="job-metrics">
          <div>
            <dt>Accuracy</dt>
            <dd>{formatPercent(release.accuracy)}</dd>
          </div>
          <div>
            <dt>Macro F1</dt>
            <dd>{formatPercent(release.macro_f1)}</dd>
          </div>
        </dl>
      )}
      {(release.min_per_class_f1 !== null || release.sample_count !== null) && (
        <div className="job-result-foot">
          {release.min_per_class_f1 !== null && (
            <span>
              Lớp yếu nhất <strong>{release.min_per_class_label}</strong> {formatPercent(release.min_per_class_f1)}
            </span>
          )}
          {release.sample_count !== null && <span>{release.sample_count} mẫu đánh giá</span>}
        </div>
      )}
    </div>
  )
}

/** Phiên bản kế tiếp: lấy số lớn nhất dạng a.b.c rồi tăng c; chưa có thì 1.0.0. */
function nextVersion(versions: (string | null | undefined)[]): string {
  let best: number[] | null = null
  for (const raw of versions) {
    const match = /^v?(\d+)\.(\d+)\.(\d+)$/.exec((raw ?? '').trim())
    if (!match) continue
    const parts = match.slice(1).map(Number)
    if (!best || parts[0] > best[0] || (parts[0] === best[0] && (parts[1] > best[1] || (parts[1] === best[1] && parts[2] > best[2])))) {
      best = parts
    }
  }
  return best ? `${best[0]}.${best[1]}.${best[2] + 1}` : '1.0.0'
}
