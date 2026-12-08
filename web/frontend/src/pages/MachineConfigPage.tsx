import { useCallback, useEffect, useMemo, useState } from 'react'

import { CameraPreview } from '../components/CameraPreview'
import { Alert, Card, EmptyState, Field, PageHeader } from '../components/ui'
import {
  ApiError,
  api,
  type MachineConfig,
  type MachineConfigField,
  type MachineConfigSection,
  type MachineConfigValue,
  type StepperPins,
} from '../lib/api'
import { RoleGate } from '../lib/auth'
import { useNotifications } from '../lib/notifications'
import { useToast } from '../lib/toast'

/**
 * Trang «Cấu hình máy»: sửa hardware.json, process.json và camera.json trên Raspberry Pi.
 *
 * Trang này không biết trước có những khoá nào. Pi gửi lên cả giá trị lẫn mô
 * tả từng ô (nhãn, đơn vị, giới hạn), trang chỉ vẽ lại — nên thêm một khoá
 * trên Pi không cần sửa web, và giới hạn không có bản sao để lệch nhau. Pi
 * cũng là nơi quyết định giá trị có hợp lệ không; ở đây chỉ chặn những lỗi gõ
 * hiển nhiên để khỏi mất một lượt gọi.
 */

type Draft = Record<string, string | boolean | Record<string, string[]>>
type Loaded = Extract<MachineConfig, { enabled: true }>

const MOTOR_LABEL: Record<string, string> = { '1': 'Động cơ 1', '2': 'Động cơ 2' }
const PIN_LABEL = ['IN1', 'IN2', 'IN3', 'IN4']

const APPLY_NOTE: Record<MachineConfigSection['apply'], string> = {
  restart: 'Lưu vào file trên Pi. Có hiệu lực sau khi chạy lại chương trình trên Pi.',
  live: 'Có hiệu lực ngay cho chu trình kế tiếp, không cần chạy lại.',
}

function isPins(value: MachineConfigValue | undefined): value is StepperPins {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function toDraft(section: MachineConfigSection): Draft {
  const draft: Draft = {}
  for (const field of section.fields) {
    const value = section.values[field.key]
    if (field.kind === 'bool') draft[field.key] = value === true
    else if (field.kind === 'choice') draft[field.key] = value === null || value === undefined ? '' : String(value)
    else if (field.kind === 'pins') {
      const pins = isPins(value) ? value : {}
      draft[field.key] = Object.fromEntries(
        Object.keys(MOTOR_LABEL).map((motor) => [
          motor,
          PIN_LABEL.map((_, index) => String(pins[motor]?.[index] ?? '')),
        ]),
      )
    } else if (field.kind === 'pins4') {
      // 4 chân của MỘT động cơ bước (bản stepper1_servo2): dùng chung ô nhập với "pins", chỉ 1 dòng.
      const pins = Array.isArray(value) ? value : []
      draft[field.key] = { '1': PIN_LABEL.map((_, index) => String(pins[index] ?? '')) }
    } else draft[field.key] = value === null || value === undefined ? '' : String(value)
  }
  return draft
}

function formatValue(value: MachineConfigValue | undefined, unit: string): string {
  if (value === null || value === undefined) return 'không dùng'
  if (typeof value === 'boolean') return value ? 'bật' : 'tắt'
  if (typeof value === 'string') return value
  if (Array.isArray(value)) return value.join(', ')       // pins4: 4 chân của 1 động cơ bước
  if (isPins(value)) {
    return Object.entries(value)
      .map(([motor, pins]) => `${MOTOR_LABEL[motor] ?? motor}: ${pins.join(', ')}`)
      .join(' · ')
  }
  return unit ? `${value} ${unit}` : String(value)
}

type Parsed = { ok: true; value: MachineConfigValue } | { ok: false; error: string }

function parseNumber(text: string, field: MachineConfigField): Parsed {
  const trimmed = text.trim().replace(',', '.')
  if (trimmed === '') {
    return field.nullable ? { ok: true, value: null } : { ok: false, error: 'chưa điền' }
  }
  const value = Number(trimmed)
  if (!Number.isFinite(value)) return { ok: false, error: 'phải là một con số' }
  if (field.kind === 'int' && !Number.isInteger(value)) return { ok: false, error: 'phải là số nguyên' }
  if ((field.min !== null && value < field.min) || (field.max !== null && value > field.max)) {
    return { ok: false, error: `phải từ ${field.min} đến ${field.max}` }
  }
  return { ok: true, value }
}

function parseField(field: MachineConfigField, raw: Draft[string]): Parsed {
  if (field.kind === 'bool') return { ok: true, value: raw === true }
  if (field.kind === 'choice') {
    const option = (field.options ?? []).find((item) => String(item.value) === raw)
    return option ? { ok: true, value: option.value } : { ok: false, error: 'chưa chọn' }
  }
  if (field.kind === 'pins') {
    const pins: StepperPins = {}
    for (const [motor, cells] of Object.entries(raw as Record<string, string[]>)) {
      pins[motor] = []
      for (const cell of cells) {
        const parsed = parseNumber(cell, { ...field, kind: 'int', nullable: false })
        if (!parsed.ok) return { ok: false, error: `${MOTOR_LABEL[motor] ?? motor}: mỗi chân ${parsed.error}` }
        pins[motor].push(parsed.value as number)
      }
    }
    return { ok: true, value: pins }
  }
  if (field.kind === 'pins4') {
    const out: number[] = []
    for (const cell of (raw as Record<string, string[]>)['1'] ?? []) {
      const parsed = parseNumber(cell, { ...field, kind: 'int', nullable: false })
      if (!parsed.ok) return { ok: false, error: `mỗi chân ${parsed.error}` }
      out.push(parsed.value as number)
    }
    return { ok: true, value: out }
  }
  return parseNumber(raw as string, field)
}

/** So sánh theo nội dung: `{"1":[5,6]}` đọc lên hai lần là hai object khác nhau. */
function sameValue(a: MachineConfigValue | undefined, b: MachineConfigValue | undefined) {
  return JSON.stringify(a ?? null) === JSON.stringify(b ?? null)
}

function SectionCard({
  section,
  locked,
  onSaved,
}: {
  section: MachineConfigSection
  /** Máy đang chạy chu trình: Pi sẽ từ chối, nên khoá nút trước. */
  locked: boolean
  onSaved: (config: Loaded) => void
}) {
  const toast = useToast()
  const notifications = useNotifications()
  const [draft, setDraft] = useState<Draft>(() => toDraft(section))
  const [errors, setErrors] = useState<Record<string, string>>({})
  const [busy, setBusy] = useState(false)

  // Pi trả về giá trị đã lưu (hoặc người khác vừa sửa): nháp theo giá trị mới.
  useEffect(() => {
    setDraft(toDraft(section))
    setErrors({})
  }, [section])

  /** Chỉ những khoá khác với giá trị đang lưu; ô gõ sai thì báo lỗi tại chỗ. */
  const pending = useMemo(() => {
    const changed: Record<string, MachineConfigValue> = {}
    const invalid: Record<string, string> = {}
    for (const field of section.fields) {
      const parsed = parseField(field, draft[field.key])
      if (!parsed.ok) invalid[field.key] = parsed.error
      else if (!sameValue(parsed.value, section.values[field.key])) changed[field.key] = parsed.value
    }
    return { changed, invalid }
  }, [draft, section])

  const changedCount = Object.keys(pending.changed).length
  const invalidCount = Object.keys(pending.invalid).length
  const dirty = changedCount > 0 || invalidCount > 0
  const atDefaults = section.fields.every((field) =>
    sameValue(section.values[field.key], section.defaults[field.key]),
  )

  const groups = useMemo(() => {
    const byGroup = new Map<string, MachineConfigField[]>()
    for (const field of section.fields) {
      byGroup.set(field.group, [...(byGroup.get(field.group) ?? []), field])
    }
    return [...byGroup.entries()]
  }, [section.fields])

  function setValue(key: string, value: Draft[string]) {
    setDraft((current) => ({ ...current, [key]: value }))
    setErrors((current) => {
      if (!(key in current)) return current
      const { [key]: _removed, ...rest } = current
      return rest
    })
  }

  async function send(payload: { values: Record<string, MachineConfigValue> } | { reset: true }) {
    setBusy(true)
    try {
      const result = await api.saveMachineConfig(section.name, payload)
      if (!result.enabled) return
      onSaved(result)
      const what = 'reset' in payload ? 'Đã đưa về mặc định' : 'Đã lưu'
      toast.success(
        section.apply === 'restart' && result.restart_required
          ? `${what} cấu hình «${section.title}». Chạy lại chương trình trên Pi để áp dụng.`
          : `${what} cấu hình «${section.title}».`,
      )
      // Thao tác này sinh một thông báo cho các quản trị viên; cập nhật chuông ngay.
      notifications.refresh()
    } catch (err) {
      if (err instanceof ApiError) setErrors(err.fieldErrors)
      toast.error((err as Error).message, { title: 'Không lưu được cấu hình' })
    } finally {
      setBusy(false)
    }
  }

  function save() {
    if (invalidCount > 0) {
      setErrors(pending.invalid)
      toast.error('Có ô chưa hợp lệ. Sửa các ô được đánh dấu rồi lưu lại.')
      return
    }
    void send({ values: pending.changed })
  }

  function reset() {
    const ok = window.confirm(
      `Đưa toàn bộ cấu hình «${section.title}» về giá trị mặc định? Các giá trị đang lưu trên Pi sẽ bị ghi đè.`,
    )
    if (ok) void send({ reset: true })
  }

  return (
    <Card title={section.title} description={APPLY_NOTE[section.apply]}>
      {section.name === 'camera' && <CameraPreview />}
      {groups.map(([group, fields]) => (
        <div className="config-group" key={group}>
          {group && <h3 className="config-group-title">{group}</h3>}
          <div className="field-grid">
            {fields.map((field) => {
              const error = errors[field.key]
              const label = field.unit ? `${field.label} (${field.unit})` : field.label
              const hint = [
                field.hint,
                `Mặc định: ${formatValue(section.defaults[field.key], field.unit)}.`,
              ]
                .filter(Boolean)
                .join(' ')

              if (field.kind === 'pins' || field.kind === 'pins4') {
                const pins = draft[field.key] as Record<string, string[]>
                return (
                  <div className={`field config-pins${error ? ' invalid' : ''}`} key={field.key}>
                    <span className="field-label">{label}</span>
                    <div className="pin-rows">
                      {Object.entries(pins).map(([motor, cells]) => (
                        <div className="pin-row" key={motor}>
                          <span>{MOTOR_LABEL[motor] ?? motor}</span>
                          {cells.map((cell, index) => (
                            <input
                              key={index}
                              className="nums"
                              inputMode="numeric"
                              value={cell}
                              aria-label={`${MOTOR_LABEL[motor] ?? motor}, chân ${PIN_LABEL[index]}`}
                              placeholder={PIN_LABEL[index]}
                              onChange={(e) =>
                                setValue(field.key, {
                                  ...pins,
                                  [motor]: cells.map((old, i) => (i === index ? e.target.value : old)),
                                })
                              }
                            />
                          ))}
                        </div>
                      ))}
                    </div>
                    {error && <span className="config-field-error" role="alert">{error}</span>}
                    <span className="field-hint">{hint}</span>
                  </div>
                )
              }

              if (field.kind === 'choice') {
                return (
                  <Field label={label} className={error ? 'invalid' : undefined} key={field.key}>
                    <select
                      value={draft[field.key] as string}
                      aria-invalid={error ? true : undefined}
                      onChange={(e) => setValue(field.key, e.target.value)}
                    >
                      {(field.options ?? []).map((option) => (
                        <option key={String(option.value)} value={String(option.value)}>
                          {option.label}
                        </option>
                      ))}
                    </select>
                    {error && <span className="config-field-error" role="alert">{error}</span>}
                    <span className="field-hint">{hint}</span>
                  </Field>
                )
              }

              if (field.kind === 'bool') {
                return (
                  <div className="field" key={field.key}>
                    <span className="field-label">{field.label}</span>
                    <label className="config-check">
                      <input
                        type="checkbox"
                        checked={draft[field.key] === true}
                        onChange={(e) => setValue(field.key, e.target.checked)}
                      />
                      {draft[field.key] === true ? 'Đang bật' : 'Đang tắt'}
                    </label>
                    <span className="field-hint">{hint}</span>
                  </div>
                )
              }

              return (
                <Field label={label} className={error ? 'invalid' : undefined} key={field.key}>
                  <input
                    className="nums"
                    inputMode="decimal"
                    value={draft[field.key] as string}
                    placeholder={field.nullable ? 'Để trống = không dùng' : undefined}
                    aria-invalid={error ? true : undefined}
                    onChange={(e) => setValue(field.key, e.target.value)}
                  />
                  {error && <span className="config-field-error" role="alert">{error}</span>}
                  <span className="field-hint">{hint}</span>
                </Field>
              )
            })}
          </div>
        </div>
      ))}

      <div className="actions">
        <button className="btn" onClick={save} disabled={!dirty || busy || locked}>
          {busy ? 'Đang gửi…' : changedCount > 0 ? `Lưu ${changedCount} thay đổi` : 'Lưu thay đổi'}
        </button>
        <button
          className="btn secondary"
          onClick={() => {
            setDraft(toDraft(section))
            setErrors({})
          }}
          disabled={!dirty || busy}
        >
          Hoàn tác
        </button>
        <button className="btn ghost" onClick={reset} disabled={atDefaults || busy || locked}>
          Về mặc định
        </button>
      </div>
    </Card>
  )
}

export function MachineConfigPage() {
  const [config, setConfig] = useState<MachineConfig | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)

  const load = useCallback(async () => {
    setLoading(true)
    try {
      setConfig(await api.getMachineConfig())
      setError(null)
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void load()
  }, [load])

  return (
    <RoleGate roles={['admin']}>
      <div className="stack">
        <PageHeader
          title="Cấu hình máy"
          description="Thông số phần cứng, chu trình và camera của Raspberry Pi. Giá trị được kiểm tra và lưu trên chính máy đếm."
          actions={
            <button className="btn secondary" onClick={() => void load()} disabled={loading}>
              Tải lại từ máy
            </button>
          }
        />

        {error && (
          <Alert variant="critical">
            <p>{error}</p>
          </Alert>
        )}

        {loading && !config ? (
          <div className="empty">
            <span className="spinner" />
          </div>
        ) : config && !config.enabled ? (
          <section className="card">
            <EmptyState icon="sliders" title="Web chưa được nối với máy đếm">
              Điền địa chỉ của Raspberry Pi vào WEB_MACHINE_URL trong web/.env rồi chạy lại backend.
            </EmptyState>
          </section>
        ) : config?.enabled ? (
          <>
            {config.running && (
              <Alert variant="info" icon="info">
                <p>Máy đang chạy một chu trình. Kết thúc hoặc huỷ mẻ rồi mới lưu được cấu hình.</p>
              </Alert>
            )}
            {config.restart_required && (
              <Alert variant="caution">
                <p>
                  Cấu hình phần cứng đã lưu khác với cấu hình chương trình đang dùng. Chạy lại chương
                  trình trên Pi để áp dụng.
                </p>
              </Alert>
            )}
            {config.sections.map((section) => (
              <SectionCard
                key={section.name}
                section={section}
                locked={config.running}
                onSaved={setConfig}
              />
            ))}
          </>
        ) : null}
      </div>
    </RoleGate>
  )
}
