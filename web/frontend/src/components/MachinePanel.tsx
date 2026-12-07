import { useState } from 'react'

import { CameraPreview } from './CameraPreview'
import { RoleGate } from '../lib/auth'
import type { BatchStatus, MachinePhase, MachineStatus, MachineTray, MachineUpload } from '../lib/api'
import { Icon, type IconName } from './Icon'
import { RetryImageButton } from './RetryImageButton'
import { Alert, Badge, Card, Meter, type Status } from './ui'

/**
 * Khung "Máy đếm" trên trang mẻ: máy đang ở bước nào, khay nào đã gửi kết quả.
 *
 * Người vận hành đứng cạnh máy hoặc ở xa đều cần trả lời được ba câu, theo thứ tự:
 * 1. Máy có đang chạy mẻ này không? (badge kết nối ở góc thẻ)
 * 2. Nó đang làm gì, còn bao lâu? (thanh 5 bước + dòng bước hiện tại + đồng hồ)
 * 3. Kết quả đã lên web chưa? (hai ô khay + dòng tự kết thúc)
 */

const STAGES: { label: string; hint: string }[] = [
  { label: 'Chuẩn bị', hint: 'Nạp model, servo về vị trí' },
  { label: 'Khay 1', hint: 'Lắc, chờ yên, chốt kết quả' },
  { label: 'Đổi khay', hint: 'Xoay sang khay 2, đổ thuốc' },
  { label: 'Khay 2', hint: 'Chờ yên, chốt kết quả' },
  { label: 'Hoàn tất', hint: 'Gửi kết quả, kết thúc mẻ' },
]

/** Bước đang làm (0–4); 5 = xong cả. */
const PHASE_STAGE: Record<MachinePhase, number> = {
  idle: -1, prepare: 0, tray1: 1, move: 2, tray2: 3, finishing: 4, done: 5, aborted: -1, error: -1,
}

const UPLOAD_LOOK: Record<MachineUpload, { status: Status; icon: IconName; label: string }> = {
  pending: { status: 'neutral', icon: 'chevron', label: 'Đang gửi' },
  ok: { status: 'good', icon: 'check', label: 'Đã lên web' },
  error: { status: 'critical', icon: 'alert', label: 'Gửi lỗi' },
  skip: { status: 'neutral', icon: 'blank', label: 'Không gửi' },
}

const IMAGE_TEXT: Record<MachineUpload, string> = {
  pending: 'Đang gửi ảnh…',
  ok: 'Đã gửi ảnh',
  error: 'Gửi ảnh lỗi',
  skip: 'Không gửi ảnh',
}

type StageState = 'done' | 'current' | 'failed' | 'todo'

function stageStates(phase: MachinePhase, reached: number): StageState[] {
  const current = PHASE_STAGE[phase]
  return STAGES.map((_, index) => {
    if (current === 5 || index < current) return 'done'
    if (index === current) return 'current'
    // Huỷ / lỗi: bước đang làm dở lúc dừng thì đánh dấu hỏng.
    if (current === -1 && index === reached) return 'failed'
    if (current === -1 && index < reached) return 'done'
    return 'todo'
  })
}

/** Bước xa nhất máy đã tới, đoán từ số khay đã chốt (khi huỷ / lỗi máy không nói đang ở đâu). */
function reachedStage(results: MachineTray[]) {
  const trays = results.map((item) => item.tray)
  if (trays.includes(2)) return 4
  if (trays.includes(1)) return 2
  return 1
}

function seconds(value: number) {
  return `${Math.round(value)} s`
}

function Stepper({ states }: { states: StageState[] }) {
  return (
    <ol className="machine-steps" aria-label="Tiến trình chu trình">
      {STAGES.map((stage, index) => {
        const state = states[index]
        return (
          <li key={stage.label} className={`machine-step ${state}`} aria-current={state === 'current' ? 'step' : undefined}>
            <span className="machine-step-dot" aria-hidden>
              {state === 'done' ? <Icon name="check" size={14} /> : state === 'failed' ? <Icon name="ban" size={14} /> : index + 1}
            </span>
            <span className="machine-step-text">
              <strong>{stage.label}</strong>
              <span>{stage.hint}</span>
            </span>
          </li>
        )
      })}
    </ol>
  )
}

function TrayUpload({ batchId, tray, item, waiting, onRetried }: { batchId: number; tray: number; item?: MachineTray; waiting: boolean; onRetried: () => void }) {
  if (!item) {
    return (
      <div className="machine-tray todo">
        <div className="machine-tray-head"><strong>Khay {tray}</strong><span className="hint">{waiting ? 'Đang chờ' : 'Chưa chốt'}</span></div>
        <p className="hint">Máy chưa chốt kết quả khay này.</p>
      </div>
    )
  }
  const look = UPLOAD_LOOK[item.web]
  return (
    <div className={`machine-tray ${look.status}`}>
      <div className="machine-tray-head">
        <strong>Khay {tray}</strong>
        <Badge status={look.status} icon={look.icon}>{look.label}</Badge>
      </div>
      <p className="machine-tray-count nums"><strong>{item.count}</strong> viên{item.defective > 0 && <span className="hint"> · {item.defective} bể</span>}</p>
      {item.web !== 'ok' && item.web_msg && <p className="hint">{item.web_msg}</p>}
      {item.web === 'ok' && item.image && <p className={`hint machine-tray-image ${item.image}`}>{IMAGE_TEXT[item.image]}{item.image === 'error' && item.image_msg ? `: ${item.image_msg}` : ''}</p>}
      {item.web === 'ok' && item.image === 'error' && <RetryImageButton batchId={batchId} tray={tray} onDone={onRetried} />}
    </div>
  )
}

function LiveProgress({ status }: { status: MachineStatus }) {
  const p = status.progress
  if (!p || !status.running) return null
  const phase = status.phase
  const watching = phase === 'tray1' || phase === 'tray2'
  if (!watching) return null
  return (
    <div className="machine-live">
      {phase === 'tray1' && (
        <Meter value={p.shake_s} max={p.tmin} caption="Đã lắc" rightCaption={`${seconds(p.shake_s)} / ${seconds(p.tmin)}`} />
      )}
      {p.need_still > 0 && (
        <Meter value={p.still_s} max={p.need_still} caption="Khay đứng yên" rightCaption={`${seconds(p.still_s)} / ${seconds(p.need_still)}`} />
      )}
      {p.temp_count !== null && (
        <div className="machine-temp">
          <span className="hint">Đếm tạm</span>
          <strong className="nums">{p.temp_count}</strong>
          <span className="hint">viên</span>
        </div>
      )}
    </div>
  )
}

/**
 * Dòng chữ dưới ảnh "Xem camera": máy đang làm gì và khung predict trên ảnh có tin được không.
 * Khung là của lần predict gần nhất, nên lúc khay đang lắc / chưa yên thì có thể lệch với hình.
 * Phân biệt lắc / chờ yên / chốt dựa vào câu `step` của Pi (xem AutoCycle._run); câu lạ thì hiện nguyên câu đó.
 */
function cameraCaption(status: MachineStatus, ours: boolean): string {
  if (!status.running) return 'Ảnh trực tiếp — máy chưa chạy mẻ nên không có khung predict'
  if (!ours) return `Ảnh trực tiếp — máy đang chạy mẻ #${status.batch_id}`
  const phase = status.phase
  const step = status.step ?? ''
  const p = status.progress
  if (phase === 'prepare') return 'Đang chuẩn bị chu trình — chưa có khung'
  if (phase === 'move') return 'Đang chuyển sang khay 2 — chưa có khung'
  if (phase === 'finishing') return 'Đang gửi kết quả lên web'
  if (phase !== 'tray1' && phase !== 'tray2') return step || 'Ảnh trực tiếp'
  const tray = phase === 'tray1' ? 1 : 2
  if ((status.results ?? []).some((item) => item.tray === tray)) return `Khay ${tray}: đã chốt — khung khớp với hình`
  if (step.includes('predict đủ')) return `Khay ${tray}: đang chốt kết quả…`
  if (phase === 'tray1' && step.includes('lắc')) return 'Khay 1: đang lắc — khung có thể lệch với hình'
  if (p && p.need_still > 0) {
    return `Khay ${tray}: chờ khay yên ${seconds(p.still_s)} / ${seconds(p.need_still)} — khung có thể lệch`
  }
  return `${step} — khung có thể lệch`
}

function FinishLine({ status }: { status: MachineStatus }) {
  if (!status.finish) return null
  if (status.finish === 'ok') {
    return <Alert icon="check"><p>Máy đã chạy xong và tự kết thúc mẻ.</p></Alert>
  }
  if (status.finish === 'pending') {
    return <Alert><p>Đang báo web kết thúc mẻ…</p></Alert>
  }
  return (
    <Alert variant="caution">
      <p><strong>Máy đã chạy xong nhưng chưa tự kết thúc mẻ.</strong> {status.finish_msg}</p>
      <p className="hint">Kiểm tra kết quả các khay rồi bấm <strong>Kết thúc</strong>.</p>
    </Alert>
  )
}

export function MachinePanel({ batchId, batchStatus, status, onRetried }: { batchId: number; batchStatus: BatchStatus; status: MachineStatus | null; onRetried: () => void }) {
  const [cameraOpen, setCameraOpen] = useState(false)
  if (!status || !status.enabled) return null

  const ours = status.batch_id === batchId
  const busyElsewhere = status.online && status.running && !ours

  let badge: JSX.Element
  if (!status.online) badge = <Badge status="critical" icon="alert">Mất kết nối</Badge>
  else if (ours && status.running) badge = <Badge status="good" icon="runs">Đang chạy mẻ này</Badge>
  else if (busyElsewhere) badge = <Badge status="warning" icon="alert">Bận mẻ #{status.batch_id}</Badge>
  else badge = <Badge status="neutral" icon="check">Sẵn sàng</Badge>

  let body: JSX.Element
  if (!status.online) {
    body = (
      <Alert variant="critical">
        <p><strong>{status.message ?? 'Không kết nối được máy đếm.'}</strong></p>
        <p className="hint">Kiểm tra máy đã bật, chương trình đang chạy và cùng mạng ZeroTier. Trang tự thử lại.</p>
      </Alert>
    )
  } else if (busyElsewhere) {
    body = (
      <p className="machine-idle">
        Máy đang chạy <strong>mẻ #{status.batch_id}</strong>. Đợi mẻ đó xong hoặc dừng nó rồi mới bắt đầu được mẻ này.
      </p>
    )
  } else if (!ours) {
    body = (
      <p className="machine-idle">
        {batchStatus === 'pending'
          ? <>Máy sẵn sàng. Bấm <strong>Bắt đầu</strong> để máy chạy mẻ này.</>
          : 'Máy không giữ thông tin chạy của mẻ này (đã chạy mẻ khác hoặc vừa khởi động lại).'}
      </p>
    )
  } else {
    const phase = status.phase ?? 'idle'
    const results = status.results ?? []
    const states = stageStates(phase, reachedStage(results))
    const stopped = phase === 'aborted' || phase === 'error'
    body = (
      <>
        <Stepper states={states} />
        <div className={`machine-now ${stopped ? 'failed' : ''}`} aria-live="polite">
          {status.running && <span className="machine-pulse" aria-hidden />}
          <span>{status.step}</span>
        </div>
        {phase === 'error' && status.error && <Alert variant="critical"><p>{status.error}</p></Alert>}
        <LiveProgress status={status} />
        <div className="machine-trays">
          {[1, 2].map((tray) => (
            <TrayUpload
              batchId={batchId}
              onRetried={onRetried}
              key={tray}
              tray={tray}
              item={results.find((item) => item.tray === tray)}
              waiting={status.running === true && PHASE_STAGE[phase] === (tray === 1 ? 1 : 3)}
            />
          ))}
        </div>
        <FinishLine status={status} />
      </>
    )
  }

  return (
    <Card
      title="Máy đếm"
      description="Cập nhật vài giây một lần khi mẻ đang chạy."
      actions={
        <div className="machine-actions">
          {status.online && (
            <RoleGate roles={['admin', 'operator']}>
              <button
                type="button"
                className="btn ghost sm"
                aria-expanded={cameraOpen}
                onClick={() => setCameraOpen((value) => !value)}
              >
                {cameraOpen ? 'Ẩn camera' : 'Xem camera'}
              </button>
            </RoleGate>
          )}
          {badge}
        </div>
      }
    >
      {/* Chỉ khi bấm "Xem camera" mới hỏi ảnh Pi; ẩn đi là ngừng hẳn. */}
      {cameraOpen && status.online && (
        <div className="machine-camera">
          {/* Người vận hành hay đứng nhìn cả chu trình mà không đụng chuột -> cho nghỉ muộn hơn (10 phút). */}
          <CameraPreview overlay idleAfterMs={10 * 60 * 1000} caption={cameraCaption(status, ours)} />
        </div>
      )}
      {body}
    </Card>
  )
}
