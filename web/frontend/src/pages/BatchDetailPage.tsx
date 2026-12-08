import { useCallback, useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { AuthImage } from '../components/AuthImage'
import { MachinePanel } from '../components/MachinePanel'
import { RetryImageButton } from '../components/RetryImageButton'
import { PillBoxes, TrayPillRows, type PillVerdict } from '../components/TrayPills'
import { Alert, Badge, BatchStatusBadge, Card, EmptyState, PageHeader, RouteBadge, Tile } from '../components/ui'
import { api, type BatchDetail, type BatchStatus, type MachineStatus, type PillEvent, type Target, type TrayCount, type TrayObject, type TrayResult } from '../lib/api'
import { RoleGate } from '../lib/auth'
import { useToast } from '../lib/toast'

const TRAYS = [1, 2] as const
/** Câu báo sau khi đổi trạng thái thành công. */
const STATUS_DONE: Record<BatchStatus, string> = {
  pending: 'Mẻ đã về trạng thái chờ chạy.',
  running: 'Đã bắt đầu mẻ.',
  paused: 'Đã tạm dừng mẻ.',
  done: 'Đã kết thúc mẻ.',
  aborted: 'Đã huỷ mẻ.',
}
const STATUS_ACTIONS: { status: BatchStatus; label: string; variant?: string }[] = [
  { status: 'running', label: 'Bắt đầu' },
  { status: 'paused', label: 'Tạm dừng', variant: 'secondary' },
  { status: 'done', label: 'Kết thúc', variant: 'secondary' },
  { status: 'aborted', label: 'Huỷ mẻ', variant: 'danger' },
]
const ALLOWED_TRANSITIONS: Record<BatchStatus, BatchStatus[]> = {
  pending: ['running', 'aborted'], running: ['paused', 'done', 'aborted'], paused: ['running', 'done', 'aborted'], done: [], aborted: [],
}

/** Hỏi lại máy và mẻ bao lâu một lần (ms). Mẻ chạy cần nhanh; chờ chạy chỉ để biết máy sẵn sàng. */
const POLL_RUNNING = 2500
const POLL_PENDING = 8000

type TraySummary = { correct: number; wrong: number; broken: number; total: number }

function normalized(value: string) {
  return value.trim().normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLocaleLowerCase('vi-VN')
}

function isBroken(label: string) {
  return ['broken', 'defective', 'cracked', 'vien be', 'sut vo', 'be vo'].includes(normalized(label))
}

function acceptedLabelsOf(target: Target | null) {
  return target
    ? [target.recognition_label, target.code, target.name].filter((label): label is string => Boolean(label)).map(normalized)
    : []
}

/** Kết luận một viên giống cách tính theo khay: viên lỗi = bể (Pi gộp vào nhãn "broken"), còn lại so nhãn với mẫu. */
function pillVerdict(pill: TrayObject, acceptedLabels: string[]): PillVerdict {
  if (pill.defect === 'DEFECTIVE' || (pill.label && isBroken(pill.label))) return 'broken'
  return pill.label && acceptedLabels.includes(normalized(pill.label)) ? 'correct' : 'wrong'
}

function summarizeTray(counts: TrayCount[], target: Target | null): TraySummary {
  const acceptedLabels = acceptedLabelsOf(target)
  return counts.reduce<TraySummary>((summary, item) => {
    summary.total += item.count
    if (isBroken(item.label)) summary.broken += item.count
    else if (acceptedLabels.includes(normalized(item.label))) summary.correct += item.count
    else summary.wrong += item.count
    return summary
  }, { correct: 0, wrong: 0, broken: 0, total: 0 })
}

function countLabel(counts: TrayCount[]) {
  return counts.map((item) => `${item.label}: ${item.count}`).join(' · ')
}

export function BatchDetailPage() {
  const { batchId } = useParams()
  const toast = useToast()
  const id = Number(batchId)
  const [batch, setBatch] = useState<BatchDetail | null>(null)
  const [events, setEvents] = useState<PillEvent[]>([])
  const [trayResults, setTrayResults] = useState<TrayResult[]>([])
  const [target, setTarget] = useState<Target | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [selectedTray, setSelectedTray] = useState<'all' | number>('all')
  const [showBoxes, setShowBoxes] = useState(true)
  const [machine, setMachine] = useState<MachineStatus | null>(null)
  const reload = useCallback(async () => {
    const [nextBatch, nextEvents, nextTrayResults, targets] = await Promise.all([
      api.getBatch(id), api.listEvents(id), api.listTrayResults(id), api.listTargets(),
    ])
    setBatch(nextBatch)
    setEvents(nextEvents)
    setTrayResults(nextTrayResults)
    setTarget(targets.find((item) => item.id === nextBatch.target_id) ?? null)
  }, [id])

  useEffect(() => { reload().catch((err: Error) => setError(err.message)) }, [reload])

  const loadMachine = useCallback(() => api.getMachine().then(setMachine).catch(() => setMachine(null)), [])
  useEffect(() => { void loadMachine() }, [loadMachine])

  // Mẻ đang chạy: hỏi máy và tải lại mẻ (kết quả khay mới, máy tự kết thúc mẻ).
  // Mẻ chờ chạy: chỉ hỏi máy. Mẻ đã xong / huỷ: không hỏi nữa. Tab ẩn thì nghỉ.
  const batchStatus = batch?.status
  useEffect(() => {
    if (batchStatus !== 'running' && batchStatus !== 'pending') return
    if (machine && !machine.enabled) return
    const timer = window.setInterval(() => {
      if (document.hidden) return
      void loadMachine()
      if (batchStatus === 'running') reload().catch(() => undefined)
    }, batchStatus === 'running' ? POLL_RUNNING : POLL_PENDING)
    return () => window.clearInterval(timer)
  }, [batchStatus, machine?.enabled, loadMachine, reload])
  async function run(action: () => Promise<unknown>, success: string) {
    try { await action(); setError(null); toast.success(success); await reload() } catch (err) { toast.error((err as Error).message) }
    void loadMachine()
  }
  // Gửi lại ảnh xong: cập nhật trạng thái máy và tải lại kết quả khay (ảnh mới).
  const afterImageRetry = () => { void loadMachine(); reload().catch((err: Error) => setError(err.message)) }

  // Máy đếm chưa tạm dừng giữa chu trình được: có nối máy thì bỏ nút Tạm dừng (backend cũng chặn).
  const actions = machine?.enabled ? STATUS_ACTIONS.filter((action) => action.status !== 'paused') : STATUS_ACTIONS
  if (!batch) return error ? <Alert variant="critical"><p>{error}</p></Alert> : <div className="empty"><span className="spinner" /></div>

  const visibleEvents = events.filter(
    (event) => event.route !== 'EMPTY_FRAME' && event.route !== 'MULTIPLE_PILLS',
  )
  const filteredEvents = selectedTray === 'all'
    ? visibleEvents
    : visibleEvents.filter((event) => event.tray_number === selectedTray)
  // "Từng viên": danh sách máy gửi kèm kết quả khay. Bản máy cũ (sự kiện từng viên) vẫn hiện bảng cũ.
  const acceptedLabels = acceptedLabelsOf(target)
  const pillTrays = TRAYS.map((tray) => trayResults.find((result) => result.tray_number === tray))
    .filter((result): result is TrayResult => Boolean(result?.objects?.length))
  const pillTotal = pillTrays.reduce((total, result) => total + (result.objects?.length ?? 0), 0)
  const shownPillTrays = selectedTray === 'all' ? pillTrays : pillTrays.filter((result) => result.tray_number === selectedTray)
  const shownPills = shownPillTrays.reduce((total, result) => total + (result.objects?.length ?? 0), 0)
  const summaries = TRAYS.map((tray) => summarizeTray(
    trayResults.find((result) => result.tray_number === tray)?.counts ?? [], target,
  ))
  const overall = summaries.reduce<TraySummary>((total, summary) => ({
    correct: total.correct + summary.correct,
    wrong: total.wrong + summary.wrong,
    broken: total.broken + summary.broken,
    total: total.total + summary.total,
  }), { correct: 0, wrong: 0, broken: 0, total: 0 })
  return (
    <div className="stack">
      <PageHeader title={`Mẻ #${batch.id}`} description={`Tạo ${new Date(batch.created_at).toLocaleString('vi-VN')}`} actions={<BatchStatusBadge status={batch.status} />} />
      <p><Link to="/batches" className="hint">← Về danh sách mẻ</Link></p>
      {error && <Alert variant="critical"><p>{error}</p></Alert>}
      <RoleGate roles={['admin', 'operator']}><div className="actions">{actions.map((action) => (
        <button key={action.status} className={`btn ${action.variant ?? ''}`} disabled={!ALLOWED_TRANSITIONS[batch.status].includes(action.status)} onClick={() => void run(() => api.setBatchStatus(id, action.status), STATUS_DONE[action.status])}>{action.label}</button>
      ))}</div></RoleGate>

      <MachinePanel batchId={batch.id} batchStatus={batch.status} status={machine} onRetried={afterImageRetry} />

      <Card title="Thông tin mẻ"><dl className="meta-grid">
        <div><dt>Mẫu chuẩn</dt><dd>{target ? `${target.code} — ${target.name}` : `#${batch.target_id}`}</dd></div>
        <div><dt>Người vận hành</dt><dd>{batch.operator ?? '—'}</dd></div>
        <div><dt>Bắt đầu</dt><dd>{batch.started_at ? new Date(batch.started_at).toLocaleString('vi-VN') : 'chưa chạy'}</dd></div>
        <div><dt>Kết thúc</dt><dd>{batch.finished_at ? new Date(batch.finished_at).toLocaleString('vi-VN') : '—'}</dd></div>
      </dl>{batch.note && <p className="hint">{batch.note}</p>}</Card>

      <Card title="Tổng hợp kết quả AI" description="Web đối chiếu nhãn AI với mẫu thuốc đã chọn của mẻ; không dùng kết luận đúng/sai từ AI.">
        <p className="headline-count"><strong>{overall.total}</strong> viên đã nhận diện <span className="hint">· {TRAYS.length} khay</span></p>
        <div className="tiles">
          <Tile label="Đúng thuốc" value={overall.correct} status="good" sub="viên" dim={overall.correct === 0} />
          <Tile label="Sai thuốc" value={overall.wrong} status="critical" sub="viên" dim={overall.wrong === 0} />
          <Tile label="Viên bể" value={overall.broken} status="warning" sub="viên" dim={overall.broken === 0} />
        </div>
      </Card>

      <Card title="Kết quả theo khay" description="Mỗi khay hiển thị số viên đúng thuốc, sai thuốc và viên bể từ snapshot AI mới nhất.">
        <div className="tray-results">{TRAYS.map((tray, index) => {
          const result = trayResults.find((item) => item.tray_number === tray)
          const summary = summaries[index]
          return <article className="tray-result" key={tray}>
            <div className="tray-result-header"><h3>Khay {tray}</h3>{result ? <Badge status="neutral">{summary.total} viên</Badge> : <span className="hint">Chưa có kết quả</span>}</div>
            {result ? <>
              <div className="tray-statuses">
                <span className="tray-status good">Đúng: <strong>{summary.correct}</strong></span>
                <span className="tray-status critical">Sai: <strong>{summary.wrong}</strong></span>
                <span className="tray-status warning">Bể: <strong>{summary.broken}</strong></span>
              </div>
              <p className="hint tray-count-labels">{result.counts.length ? countLabel(result.counts) : 'Khay trống: máy đã đếm, không có viên nào.'}</p>
            </> : <p className="hint">AI chưa gửi số lượng cho khay này.</p>}
          </article>
        })}</div>
      </Card>

      <Card title="Ảnh theo khay" description="Ảnh máy chụp lúc chốt kết quả từng khay. Khung do web vẽ từ vị trí từng viên máy gửi: xanh = đúng thuốc, đỏ = sai thuốc, vàng = viên bể."
        actions={trayResults.some((result) => result.objects?.some((pill) => pill.bbox)) ? <label className="toggle-inline">
          <input type="checkbox" checked={showBoxes} onChange={(event) => setShowBoxes(event.target.checked)} /> Hiện khung từng viên
        </label> : undefined}>
        <div className="tray-images">{TRAYS.map((tray) => {
          const trayResult = trayResults.find((result) => result.tray_number === tray)
          const trayEvent = visibleEvents.find((event) => event.tray_number === tray)
          return <article className="tray-image" key={tray}>
            <div className="tray-image-header"><h3>Khay {tray}</h3><span className="hint">{trayResult?.image_path || trayEvent?.image_path ? 'Đã nhận ảnh' : 'Chưa nhận ảnh'}</span></div>
            {/* Khay đã có số lượng mà thiếu ảnh (gửi lỗi, kể cả sau khi Pi chạy lại): nhờ máy gửi lại. */}
            {trayResult && !trayResult.image_path && machine?.enabled && (batch.status === 'running' || batch.status === 'done') && tray <= 2 && (
              <RetryImageButton batchId={batch.id} tray={tray} label="Gửi lại ảnh từ máy" onDone={afterImageRetry} />
            )}
            {trayResult?.image_path || trayEvent?.image_path ? <div className="tray-image-frame">
              <AuthImage src={trayResult?.image_path ?? trayEvent?.image_path ?? ''} version={trayResult?.updated_at} alt={`Ảnh chốt kết quả khay ${tray}`} shared />
              {showBoxes && trayResult?.image_path && trayResult.objects?.length
                ? <PillBoxes objects={trayResult.objects} verdict={(pill) => pillVerdict(pill, acceptedLabels)} /> : null}
            </div> : <div className="tray-image-empty">Chưa có ảnh cho khay này</div>}
          </article>
        })}</div>
      </Card>

      <section className="card"><div className="card-header">
        <div><h2>Từng viên</h2><p className="hint">{pillTotal
          ? `${shownPills} / ${pillTotal} viên · ảnh cắt từ ảnh chốt khay`
          : `${filteredEvents.length} / ${visibleEvents.length} viên`}</p></div>
        <label className="table-filter"><span>Khay</span><select value={selectedTray} onChange={(event) => setSelectedTray(event.target.value === 'all' ? 'all' : Number(event.target.value))}>
          <option value="all">Tất cả khay</option>{TRAYS.map((tray) => <option key={tray} value={tray}>Khay {tray}</option>)}
        </select></label>
      </div>
      {pillTotal > 0 ? (shownPills === 0
        ? <EmptyState icon="inbox" title="Khay này chưa có viên nào">Chọn khay khác hoặc xem tất cả khay.</EmptyState>
        : <div className="table-wrap"><table className="pill-table"><thead><tr><th>Ảnh</th><th className="num">#</th><th>Khay</th><th>Nhãn AI</th><th className="num">Độ tin cậy</th><th>Kết luận</th><th className="num">Khả năng lỗi</th></tr></thead><tbody>
          {shownPillTrays.map((result) => <TrayPillRows key={result.tray_number} tray={result.tray_number} objects={result.objects ?? []}
            imagePath={result.image_path} version={result.updated_at} verdict={(pill) => pillVerdict(pill, acceptedLabels)} />)}
        </tbody></table></div>)
      : visibleEvents.length === 0 ? <EmptyState icon="pill" title="Chưa có viên nào được ghi nhận">Máy gửi danh sách từng viên kèm kết quả mỗi khay khi chốt khay.</EmptyState>
        : filteredEvents.length === 0 ? <EmptyState icon="inbox" title="Khay này chưa có lần soi nào">Chọn khay khác hoặc xem tất cả khay.</EmptyState>
        : <div className="table-wrap"><table><thead><tr><th className="num">#</th><th>Lúc</th><th>Khay</th><th>Kết quả</th><th>Lý do</th></tr></thead><tbody>
          {filteredEvents.map((event) => <tr key={event.id}><td className="num">{event.sequence}</td><td className="hint">{new Date(event.created_at).toLocaleTimeString('vi-VN')}</td><td>{event.tray_number ? `Khay ${event.tray_number}` : 'Chưa gán khay'}</td><td><RouteBadge route={event.route} /></td><td className="cell-reason">{event.reason}</td></tr>)}
        </tbody></table></div>}
      </section>
    </div>
  )
}
