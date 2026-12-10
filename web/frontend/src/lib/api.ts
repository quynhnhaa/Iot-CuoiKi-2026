const BASE = import.meta.env.VITE_API_BASE ?? '/api'

const TOKEN_STORAGE_KEY = 'pill-counter.access-token'

/**
 * Token nằm trong localStorage: đủ cho bản demo, nhưng một lỗi XSS trên trang
 * này sẽ đọc được token. Khi chạy thật nên chuyển sang cookie HttpOnly + CSRF.
 */
export const tokenStore = {
  read(): string | null {
    try {
      return localStorage.getItem(TOKEN_STORAGE_KEY)
    } catch {
      return null
    }
  },
  write(token: string | null) {
    try {
      if (token === null) localStorage.removeItem(TOKEN_STORAGE_KEY)
      else localStorage.setItem(TOKEN_STORAGE_KEY, token)
    } catch {
      /* chế độ riêng tư hoặc site data bị chặn: phiên chỉ sống trong tab này */
    }
  },
}

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    /** Lỗi theo từng ô nhập (khoá -> lý do), khi backend có gửi kèm. */
    readonly fieldErrors: Record<string, string> = {},
  ) {
    super(message)
  }
}

/** Gọi khi token hết hiệu lực để lớp giao diện đưa người dùng về trang đăng nhập. */
let onUnauthorized: (() => void) | null = null
export function setUnauthorizedHandler(handler: (() => void) | null) {
  onUnauthorized = handler
}

type RequestOptions = RequestInit & { token?: string | null; skipAuthRedirect?: boolean }

async function request<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const { token, skipAuthRedirect, headers, ...init } = options
  const bearer = token === undefined ? tokenStore.read() : token

  const response = await fetch(`${BASE}${path}`, {
    headers: {
      'Content-Type': 'application/json',
      ...(bearer ? { Authorization: `Bearer ${bearer}` } : {}),
      ...headers,
    },
    ...init,
  })

  if (response.status === 401 && !skipAuthRedirect) {
    tokenStore.write(null)
    onUnauthorized?.()
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw new ApiError(body?.detail ?? `Lỗi ${response.status}`, response.status, body?.field_errors ?? {})
  }
  if (response.status === 204) return undefined as T
  return response.json() as Promise<T>
}

/**
 * Tải một file về. Không dùng thẻ `<a href>` được: endpoint cần header
 * `Authorization`, mà thẻ `<a>` thì không gắn header nào. Nên phải fetch lấy
 * blob rồi mới dựng link tạm.
 */
async function requestFile(path: string, signal?: AbortSignal): Promise<{ blob: Blob; filename: string }> {
  const bearer = tokenStore.read()
  const response = await fetch(`${BASE}${path}`, {
    headers: bearer ? { Authorization: `Bearer ${bearer}` } : {},
    signal,
  })

  if (response.status === 401) {
    tokenStore.write(null)
    onUnauthorized?.()
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw new ApiError(body?.detail ?? `Lỗi ${response.status}`, response.status, body?.field_errors ?? {})
  }

  const disposition = response.headers.get('content-disposition') ?? ''
  const match = /filename="([^"]+)"/.exec(disposition)
  return { blob: await response.blob(), filename: match?.[1] ?? 'thong-ke.csv' }
}

async function requestForm<T>(path: string, formData: FormData): Promise<T> {
  const bearer = tokenStore.read()
  const response = await fetch(`${BASE}${path}`, {
    method: 'POST',
    headers: bearer ? { Authorization: `Bearer ${bearer}` } : {},
    body: formData,
  })
  if (response.status === 401) {
    tokenStore.write(null)
    onUnauthorized?.()
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw new ApiError(body?.detail ?? `Lỗi ${response.status}`, response.status, body?.field_errors ?? {})
  }
  return response.json() as Promise<T>
}

// --- Xác thực ---------------------------------------------------------------

export type Role = 'admin' | 'operator' | 'viewer' | 'machine' | 'trainer'

export type LoginChallenge = {
  /** 'authenticated' = backend tắt xác thực hai lớp (WEB_MFA_ENABLED=false), có access_token luôn. */
  stage: 'totp_required' | 'enrollment_required' | 'authenticated'
  mfa_token: string
  expires_in_seconds: number
  access_token?: string | null
}

export type TokenResponse = {
  access_token: string
  token_type: string
  expires_in_seconds: number
  role: Role
  username: string
}

export type EnrollmentConfirm = TokenResponse & { recovery_codes: string[] }

export type Me = {
  id: number
  username: string
  full_name: string | null
  role: Role
  totp_enabled: boolean
  last_login_at: string | null
  unused_recovery_codes: number
}

// --- Dữ liệu nghiệp vụ ------------------------------------------------------

export type Target = {
  id: number
  code: string
  name: string
  recognition_label: string | null
  note: string | null
  created_at: string
  image_count: number
  /** Ảnh đại diện (ảnh đầu tiên); null = chưa có ảnh. */
  cover_image_id: number | null
}

/** Ảnh mẫu của một loại thuốc (tải file qua api.targetImagePath). */
export type TargetImage = {
  id: number
  original_name: string
  created_at: string
}

/** Nhãn lớp model học cho loại thuốc: giống backend (recognition_label, trống thì mã). */
export function targetLabel(target: Pick<Target, 'code' | 'recognition_label'>): string {
  return target.recognition_label?.trim() || target.code.trim()
}

export type BatchStatus = 'pending' | 'running' | 'paused' | 'done' | 'aborted'

export type Batch = {
  id: number
  target_id: number
  /** null = mẻ đếm mở: không biết trước số viên. */
  requested_count: number | null
  status: BatchStatus
  operator: string | null
  note: string | null
  created_at: string
  started_at: string | null
  finished_at: string | null
  /** Phiên bản model Pi dùng cho mẻ; null = không có máy hoặc mẻ cũ. */
  model_version?: string | null
}

/** Nhãn phiên bản model của mẻ: 'fallback' = Pi dùng bundle chép tay vì bản OTA không nạp được. */
export function modelVersionLabel(version: string | null | undefined, short = false): string {
  if (!version) return '—'
  if (version === 'fallback') return short ? 'Dự phòng' : 'Bundle dự phòng (bản OTA không nạp được)'
  return `v${version}`
}

export type Route = 'EMPTY_FRAME' | 'MULTIPLE_PILLS' | 'WRONG_DRUG' | 'DEFECTIVE' | 'ACCEPTED'

/** Tổng cả mẻ từ kết quả khay: đúng thuốc / sai thuốc / viên hư (backend đã tính và lưu). */
export type BatchTotals = { correct: number; wrong: number; broken: number; total: number }

export type BatchDetail = Batch & { totals: BatchTotals }

export type PillEvent = {
  id: number
  batch_id: number
  sequence: number
  tray_number: number | null
  pill_count: number
  image_usable: boolean
  identity_verified: boolean
  target_matches: boolean
  defect_status: string
  identity_gate_validated: boolean
  hardware_ready: boolean
  route: Route
  release_allowed: boolean
  requires_drop_confirmation: boolean
  reason: string
  drop_confirmed: boolean
  image_path: string | null
  created_at: string
}

/** Snapshot AI: so vien cua tung nhan trong mot khay. */
export type TrayCount = { label: string; count: number }

/** Một viên máy nhận ra trong khay; bbox = [x, y, rộng, cao] tỉ lệ 0-1 của ảnh chốt khay. */
export type TrayObject = {
  id: number
  label: string | null
  confidence: number | null
  defect: string | null
  p_defect: number | null
  bbox: number[] | null
  /** Kết luận so với mẫu của mẻ, backend tính khi nhận kết quả. */
  verdict?: 'correct' | 'wrong' | 'broken' | null
}

export type TrayResult = {
  tray_number: number
  counts: TrayCount[]
  image_path: string | null
  /** null = máy không gửi từng viên (bản cũ). */
  objects?: TrayObject[] | null
  /** Số viên đúng thuốc / sai thuốc / viên hư — backend tính và lưu khi nhận kết quả. */
  correct: number
  wrong: number
  broken: number
  created_at: string
  updated_at: string
}

/** Giai đoạn chu trình của máy đếm (Pi), xem hardware-pi4/API.md. */
export type MachinePhase = 'idle' | 'prepare' | 'tray1' | 'move' | 'tray2' | 'finishing' | 'done' | 'aborted' | 'error'

/** Gửi một khay lên web: pending đang gửi, ok đã gửi, error lỗi, skip không gửi. */
export type MachineUpload = 'pending' | 'ok' | 'error' | 'skip'

export type MachineTray = {
  tray: number
  count: number
  defective: number
  counts: TrayCount[]
  web: MachineUpload
  web_msg: string
  /** Gửi ảnh chốt khay (sau số lượng). Pi cũ không có trường này. */
  image?: MachineUpload | null
  image_msg?: string
}

export type MachineStatus = {
  /** false = web không nối máy (WEB_MACHINE_URL trống). */
  enabled: boolean
  online: boolean
  message?: string
  running?: boolean
  batch_id?: number | null
  phase?: MachinePhase
  step?: string
  error?: string | null
  /** Máy báo web kết thúc mẻ: null chưa tới bước này. */
  finish?: 'pending' | 'ok' | 'error' | 'skip' | null
  finish_msg?: string
  progress?: { shake_s: number; tmin: number; still_s: number; need_still: number; temp_count: number | null }
  results?: MachineTray[]
  /** Model trên máy, do Pi tự báo trong /api/status (hardware-pi4/model_update.py). */
  model?: MachineModel | null
}

export type MachineModel = {
  /** Bản OTA đang nằm trên đĩa (thư mục current); null = dùng bundle chép tay. */
  version: string | null
  /** Phiên bản đang nạp trong bộ nhớ; null = chưa nạp hoặc đang dùng bundle chép tay (xem `loaded`). */
  loaded_version?: string | null
  /** Đã nạp model vào bộ nhớ chưa (nạp khi bật predict / chạy mẻ). */
  loaded?: boolean
  updating: boolean
  /** Kết quả lần cập nhật gần nhất (null = chưa cập nhật lần nào từ khi chương trình chạy). */
  last_ok: boolean | null
  last_msg: string
  /** Giờ máy Pi, dạng "HH:MM:SS dd/mm". */
  last_at: string | null
}

// --- Cấu hình máy đếm -------------------------------------------------------

/** 4 chân GPIO (IN1–IN4) cho từng động cơ bước. */
export type StepperPins = Record<string, number[]>
export type MachineConfigValue = number | boolean | string | null | StepperPins

/** Mô tả một ô nhập. Do Pi gửi lên: nhãn và giới hạn chỉ có một bản, nằm trên máy. */
export type MachineConfigField = {
  key: string
  label: string
  /** choice = chọn một trong `options` (vd khung hình camera 16:9 / 4:3 / 1:1). */
  kind: 'int' | 'float' | 'bool' | 'pins' | 'choice'
  options?: { value: string | number; label: string }[] | null
  /** Chỉ cho kind "pins": các động cơ cần nhập chân (vd ["1"] ở bản servo 2). */
  motors?: string[]
  min: number | null
  max: number | null
  step: number | null
  unit: string
  group: string
  nullable: boolean
  hint: string
}

export type MachineConfigSection = {
  name: 'hardware' | 'process' | 'camera'
  title: string
  /** restart = lưu xong phải chạy lại chương trình trên Pi; live = có hiệu lực ngay. */
  apply: 'restart' | 'live'
  fields: MachineConfigField[]
  values: Record<string, MachineConfigValue>
  defaults: Record<string, MachineConfigValue>
}

export type MachineConfig =
  | { enabled: false }
  | {
      enabled: true
      sections: MachineConfigSection[]
      /** File hardware.json đã lưu khác với cấu hình chương trình đang chạy. */
      restart_required: boolean
      running: boolean
    }

// --- Thông báo --------------------------------------------------------------

export type NotificationLevel = 'info' | 'success' | 'warning' | 'error'

export type AppNotification = {
  id: number
  kind: string
  level: NotificationLevel
  title: string
  message: string
  /** Đường dẫn trong giao diện, ví dụ '/model-releases'. */
  link: string | null
  created_at: string
  is_read: boolean
  /** Chính người đang xem gây ra sự kiện này. */
  is_own: boolean
}

export type NotificationList = { items: AppNotification[]; unread_count: number }

export type User = {
  id: number
  username: string
  full_name: string | null
  role: Role
  is_active: boolean
  totp_enabled: boolean
  created_at: string
  last_login_at: string | null
  locked_until: string | null
  note: string | null
}

export type UserCreated = User & { api_key: string | null }

// --- Phát hành OTA Model AI -------------------------------------------------

export type ReleaseStatus = 'draft' | 'published' | 'archived'
export type DeviceOtaState = 'idle' | 'downloading' | 'verifying' | 'applied' | 'rolled_back' | 'failed'
export type QualityGateStatus = 'passed' | 'failed' | 'demo'

export type QualityGateMetrics = {
  accuracy: number | null
  macro_f1: number | null
  min_per_class_f1: number | null
  min_per_class_label: string | null
  per_class_f1: Record<string, number>
  per_class_support: Record<string, number>
  recognizer: string | null
  evaluated_classes: string[]
  sample_count: number | null
  dataset_id: string | null
  dataset_fingerprint: string | null
  verifier_status: string
  unknown_false_accept_rate: number | null
  fixed_components_compatible: boolean | null
}

export type QualityGateDelta = {
  baseline_version: string
  accuracy: number
  macro_f1: number
  min_per_class_f1: number | null
}

export type QualityGateResult = {
  status: QualityGateStatus
  bundle_kind: 'production' | 'demo'
  deployment_scope: string
  publishable: boolean
  is_rollback: boolean
  comparison_comparable: boolean | null
  metrics: QualityGateMetrics
  delta: QualityGateDelta | null
  reasons: string[]
  warnings: string[]
  /** Lớp thuốc bản đang chạy có mà bản này không có; khác rỗng thì xuất bản phải xác nhận. */
  dropped_targets: string[]
}

export type ModelRelease = {
  id: number
  version: string
  status: ReleaseStatus
  filename: string
  sha256: string
  size_bytes: number
  changelog: string | null
  manifest: Record<string, unknown>
  quality_gate: QualityGateResult
  uploaded_by_username: string | null
  published_by_username: string | null
  created_at: string
  published_at: string | null
  // Chi co trong response cua publish: ket qua web goi Pi cap nhat ngay.
  pi_update?: PiUpdateResult | null
}

export type PiUpdateResult = {
  state: 'started' | 'busy' | 'offline' | 'disabled' | 'error'
  message: string
  /** Chỉ khi busy: Pi đang cập nhật bản khác hay đang chạy mẻ. */
  reason?: 'updating' | 'batch'
  /** Web đang tự gọi lại Pi ở nền (khi busy hoặc offline). */
  retrying?: boolean
}

export type DeviceOtaStatus = {
  machine_user_id: number
  machine_username: string
  current_version: string | null
  target_version: string | null
  state: DeviceOtaState
  last_error: string | null
  updated_at: string | null
}

export type TrainingJobStatus = 'pending' | 'running' | 'done' | 'failed' | 'cancelled'

/** Model nhận diện train được và chạy bằng NCNN trên gói Pi 4. */
export type TrainingRecognizer = 'dinov2_small' | 'convnext_femto' | 'convnext_nano'

export const TRAINING_RECOGNIZERS: { value: TrainingRecognizer; label: string; hint: string }[] = [
  {
    value: 'dinov2_small',
    label: 'DINOv2-S (336 px) — mặc định',
    hint: 'Chính xác nhất trong 3 lựa chọn, chậm nhất (~85 MiB).',
  },
  {
    value: 'convnext_nano',
    label: 'ConvNeXt-Nano (288 px)',
    hint: 'Gần DINOv2-S, nhanh hơn khoảng 3 lần trên PC (~58 MiB).',
  },
  {
    value: 'convnext_femto',
    label: 'ConvNeXt-Femto (288 px)',
    hint: 'Nhẹ và nhanh nhất (~19 MiB), kém chính xác hơn một chút.',
  },
]

export function trainingRecognizerLabel(value: TrainingRecognizer): string {
  return TRAINING_RECOGNIZERS.find((item) => item.value === value)?.label ?? value
}

export type TrainingJobRelease = {
  id: number
  version: string
  status: ReleaseStatus
  gate_status: QualityGateStatus
  publishable: boolean
  warning_count: number
  accuracy: number | null
  macro_f1: number | null
  min_per_class_f1: number | null
  min_per_class_label: string | null
  sample_count: number | null
}

export type TrainingJob = {
  id: number
  target_version: string
  status: TrainingJobStatus
  note: string | null
  recognizer: TrainingRecognizer
  /** Loại thuốc của job; null = mọi loại có ảnh (job tạo trước khi có chọn thuốc). */
  targets: { id: number; code: string; label: string }[] | null
  /** Số loại đã chọn nhưng không còn trong CSDL (không có trong targets). */
  missing_target_count: number
  /** Danh sách lưu trong job không đọc được: job không lấy loại nào. */
  targets_unreadable: boolean
  release_id: number | null
  release: TrainingJobRelease | null
  log: string | null
  log_truncated: boolean
  created_at: string
  started_at: string | null
  last_seen_at: string | null
  finished_at: string | null
}

// --- Thống kê ---------------------------------------------------------------

export type StatsPeriod = 'day' | 'week' | 'month'

/** Số viên lấy từ kết quả khay (backend đã tính đúng/sai/bể); mẻ đã huỷ không tính. */
export type StatsTotals = {
  batches: number
  correct: number
  wrong: number
  broken: number
  total: number
}

/** Một kỳ: một ngày, một tuần hoặc một tháng. */
export type StatsRow = StatsTotals & {
  /** Ngày đầu kỳ, dạng ISO — dùng làm khoá, không phải để hiện. */
  key: string
  /** Chuỗi hiện cho người đọc: '28/10/2026', 'Tuần 44/2026 (26/10 - 01/11)'. */
  label: string
}

export type StatsResponse = {
  period: StatsPeriod
  from: string
  to: string
  rows: StatsRow[]
  totals: StatsTotals
}

export type StatsQuery = { period: StatsPeriod; from?: string; to?: string }

function statsQuery({ period, from, to }: StatsQuery): string {
  const params = new URLSearchParams({ period })
  if (from) params.set('from', from)
  if (to) params.set('to', to)
  return params.toString()
}

export const api = {
  health: () => request<Record<string, unknown>>('/health', { token: null }),

  // Bước một. Không trả access token; mfa_token chỉ dùng cho bước hai.
  login: (username: string, password: string) =>
    request<LoginChallenge>('/auth/login', {
      method: 'POST',
      body: JSON.stringify({ username, password }),
      token: null,
      skipAuthRedirect: true,
    }),

  // Bước hai.
  verifyTotp: (mfaToken: string, code: string) =>
    request<TokenResponse>('/auth/login/verify', {
      method: 'POST',
      body: JSON.stringify({ code }),
      token: mfaToken,
      skipAuthRedirect: true,
    }),

  verifyRecoveryCode: (mfaToken: string, recoveryCode: string) =>
    request<TokenResponse>('/auth/login/recovery', {
      method: 'POST',
      body: JSON.stringify({ recovery_code: recoveryCode }),
      token: mfaToken,
      skipAuthRedirect: true,
    }),

  enroll: (mfaToken: string) =>
    request<{ secret: string; otpauth_uri: string }>('/auth/totp/enroll', {
      method: 'POST',
      token: mfaToken,
      skipAuthRedirect: true,
    }),

  confirmEnrollment: (mfaToken: string, code: string) =>
    request<EnrollmentConfirm>('/auth/totp/confirm', {
      method: 'POST',
      body: JSON.stringify({ code }),
      token: mfaToken,
      skipAuthRedirect: true,
    }),

  me: () => request<Me>('/auth/me'),

  changePassword: (currentPassword: string, newPassword: string) =>
    request<void>('/auth/password', {
      method: 'POST',
      body: JSON.stringify({ current_password: currentPassword, new_password: newPassword }),
    }),

  listTargets: () => request<Target[]>('/targets'),
  listTargetImages: (targetId: number) => request<TargetImage[]>(`/targets/${targetId}/images`),
  /** Đường dẫn cho AuthImage (ảnh cần đăng nhập). */
  targetImagePath: (targetId: number, imageId: number) => `/api/targets/${targetId}/images/${imageId}`,
  /** Ảnh thu nhỏ (~320 px) cho ô đại diện; xem ảnh lớn thì dùng targetImagePath. */
  targetThumbPath: (targetId: number, imageId: number) => `/api/targets/${targetId}/images/${imageId}/thumb`,
  createTargetWithImages: (payload: {
    code: string
    name: string
    recognition_label?: string | null
    note?: string | null
    images: File[]
  }) => {
    const form = new FormData()
    form.append('code', payload.code)
    form.append('name', payload.name)
    if (payload.recognition_label?.trim()) {
      form.append('recognition_label', payload.recognition_label.trim())
    }
    if (payload.note?.trim()) form.append('note', payload.note.trim())
    for (const img of payload.images) form.append('images', img)
    return requestForm<Target>('/targets/with-images', form)
  },

  /** Bổ sung ảnh cho mẫu đã có (admin). Trả mẫu đã cập nhật (image_count, cover_image_id). */
  addTargetImages: (targetId: number, images: File[]) => {
    const form = new FormData()
    for (const img of images) form.append('images', img)
    return requestForm<Target>(`/targets/${targetId}/images`, form)
  },
  /** Xoá một ảnh mẫu (admin). Server từ chối nếu mẫu chỉ còn 2 ảnh. */
  deleteTargetImage: (targetId: number, imageId: number) =>
    request<Target>(`/targets/${targetId}/images/${imageId}`, { method: 'DELETE' }),

  listTrainingJobs: (params?: { limit?: number; before_id?: number }) => {
    const query = new URLSearchParams()
    if (params?.limit !== undefined) query.set('limit', String(params.limit))
    if (params?.before_id !== undefined) query.set('before_id', String(params.before_id))
    const suffix = query.toString()
    return request<TrainingJob[]>(`/training-jobs${suffix ? `?${suffix}` : ''}`)
  },
  getTrainingJob: (id: number) => request<TrainingJob>(`/training-jobs/${id}`),
  createTrainingJob: (payload: {
    target_version: string
    note?: string | null
    recognizer: TrainingRecognizer
    target_ids: number[]
  }) =>
    request<TrainingJob>('/training-jobs', { method: 'POST', body: JSON.stringify(payload) }),
  cancelTrainingJob: (id: number) =>
    request<TrainingJob>(`/training-jobs/${id}/cancel`, { method: 'POST' }),

  listBatches: () => request<Batch[]>('/batches'),
  getBatch: (id: number) => request<BatchDetail>(`/batches/${id}`),
  createBatch: (payload: { target_id: number; requested_count?: number; operator?: string }) =>
    request<Batch>('/batches', { method: 'POST', body: JSON.stringify(payload) }),
  setBatchStatus: (id: number, status: BatchStatus) =>
    request<Batch>(`/batches/${id}/status`, {
      method: 'PATCH',
      body: JSON.stringify({ status }),
    }),

  getMachine: () => request<MachineStatus>('/machine'),
  /** Nhờ máy đếm gửi lại ảnh chốt khay (ảnh gửi lỗi lúc chạy). */
  retryTrayImage: (batchId: number, tray: number) =>
    request<{ ok: boolean; message: string }>('/machine/retry-image', {
      method: 'POST',
      body: JSON.stringify({ batch_id: batchId, tray }),
    }),
  /** Tải file sau API có đăng nhập; path dạng '/api/...' như backend trả về. */
  getProtectedFile: async (path: string, signal?: AbortSignal) =>
    (await requestFile(path.replace(/^\/api/, ''), signal)).blob,

  getMachineConfig: () => request<MachineConfig>('/machine/config'),
  saveMachineConfig: (
    section: MachineConfigSection['name'],
    payload: { values: Record<string, MachineConfigValue> } | { reset: true },
  ) =>
    request<MachineConfig>(`/machine/config/${section}`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),

  listNotifications: (params: { after_id?: number; limit?: number } = {}) => {
    const query = new URLSearchParams()
    if (params.after_id !== undefined) query.set('after_id', String(params.after_id))
    if (params.limit !== undefined) query.set('limit', String(params.limit))
    const suffix = query.toString()
    return request<NotificationList>(`/notifications${suffix ? `?${suffix}` : ''}`)
  },
  markNotificationRead: (id: number) =>
    request<void>(`/notifications/${id}/read`, { method: 'POST' }),
  markAllNotificationsRead: () => request<void>('/notifications/read-all', { method: 'POST' }),

  listEvents: (batchId: number) => request<PillEvent[]>(`/batches/${batchId}/events`),
  listTrayResults: (batchId: number) => request<TrayResult[]>(`/batches/${batchId}/tray-results`),
  replaceTrayResult: (batchId: number, trayNumber: number, payload: { counts: TrayCount[]; image_path?: string | null }) =>
    request<TrayResult>(`/batches/${batchId}/tray-results/${trayNumber}`, {
      method: 'PUT', body: JSON.stringify(payload),
    }),
  confirmDrop: (batchId: number, eventId: number, dropConfirmed: boolean) =>
    request<PillEvent>(`/batches/${batchId}/events/${eventId}/drop`, {
      method: 'PATCH',
      body: JSON.stringify({ drop_confirmed: dropConfirmed }),
    }),

  getStats: (query: StatsQuery) => request<StatsResponse>(`/stats?${statsQuery(query)}`),
  downloadStatsCsv: (query: StatsQuery) => requestFile(`/stats/export.csv?${statsQuery(query)}`),

  listUsers: () => request<User[]>('/users'),
  createUser: (payload: {
    username: string
    role: Role
    full_name?: string | null
    password?: string | null
  }) => request<UserCreated>('/users', { method: 'POST', body: JSON.stringify(payload) }),
  updateUser: (id: number, payload: { is_active?: boolean; role?: Role }) =>
    request<User>(`/users/${id}`, { method: 'PATCH', body: JSON.stringify(payload) }),
  resetTotp: (id: number) => request<User>(`/users/${id}/reset-totp`, { method: 'POST' }),
  rotateApiKey: (id: number) =>
    request<UserCreated>(`/users/${id}/rotate-api-key`, { method: 'POST' }),

  listModelReleases: (params?: { limit?: number; offset?: number; before_id?: number }) => {
    const query = new URLSearchParams()
    if (params?.limit !== undefined) query.set('limit', String(params.limit))
    if (params?.before_id !== undefined) query.set('before_id', String(params.before_id))
    else if (params?.offset !== undefined) query.set('offset', String(params.offset))
    const suffix = query.toString()
    return request<ModelRelease[]>(`/model-releases${suffix ? `?${suffix}` : ''}`)
  },
  uploadModelRelease: (file: File, changelog?: string) => {
    const form = new FormData()
    form.append('file', file)
    if (changelog?.trim()) form.append('changelog', changelog.trim())
    return requestForm<ModelRelease>('/model-releases', form)
  },
  publishModelRelease: (id: number, confirmDroppedTargets = false) =>
    request<ModelRelease>(
      `/model-releases/${id}/publish${confirmDroppedTargets ? '?confirm_dropped_targets=true' : ''}`,
      { method: 'POST' },
    ),
  listDeviceOtaStatuses: () => request<DeviceOtaStatus[]>('/model-releases/devices'),
  requestPiModelUpdate: () => request<PiUpdateResult>('/machine/update-model', { method: 'POST' }),
  deleteModelRelease: (id: number) => request<void>(`/model-releases/${id}`, { method: 'DELETE' }),
}
