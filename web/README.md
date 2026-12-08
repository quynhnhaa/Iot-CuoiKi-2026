# Web quản lý — máy đếm và loại viên thuốc lỗi

Giao diện và API quản lý **dữ liệu nghiệp vụ và lịch sử** của đồ án: tài khoản, mẫu chuẩn, mẻ đếm, kết quả theo khay (đúng thuốc / sai thuốc / viên bể, từng viên kèm ảnh) và thống kê. Nhánh AI nằm ở [`../model`](../model/README.md).

> Nguyên mẫu kỹ thuật. Không dùng để nhận dạng, đếm hoặc cấp phát thuốc thật cho bệnh nhân.

## Ranh giới với ThingsBoard

Hệ thống dùng **cả hai**. ThingsBoard lo telemetry thời gian thực và màn hình điều khiển; web này giữ dữ liệu nghiệp vụ, lịch sử và bộ đếm chính thức. Phân chia để tránh hai nơi cùng giữ một bộ đếm rồi lệch nhau:

| | ThingsBoard | Web này |
|---|---|---|
| Telemetry thời gian thực, trạng thái máy, lỗi phần cứng | ✅ | ❌ |
| Nút bắt đầu / tạm dừng / kết thúc / huỷ trên màn hình vận hành | ✅ | ✅ (có nối máy đếm thì không có tạm dừng) |
| Tài khoản, mẫu chuẩn, mẻ đếm, kết quả theo khay, lịch sử | ❌ | ✅ |
| Số viên **chính thức** của một mẻ | ❌ | ✅ (đúng / sai / bể backend tính từ kết quả khay và lưu lại) |

### Dữ liệu chảy thế nào

```
                 telemetry (bộ đếm, trạng thái mẻ)
Web  ──────────────────────────────────────────────▶  ThingsBoard
     ◀──────────────────────────────────────────────
          lệnh start / pause / stop / abort
```

**Chiều ra** — sau mỗi lần đổi trạng thái mẻ hoặc nhận kết quả khay, web đẩy telemetry lên ThingsBoard: `correct_total` (đúng thuốc), `wrong_total` (sai thuốc), `broken_total` (viên bể), `total` — cùng con số đã lưu mà trang mẻ và thống kê đang hiện.

Việc đẩy chạy **ở nền sau khi request đã trả lời**, và mọi lỗi mạng đều bị nuốt rồi ghi log. ThingsBoard sập thì dashboard trễ số, còn mẻ đang chạy vẫn chạy — có kiểm thử riêng cho điều này.

**Chiều vào** — dashboard gọi `POST /api/thingsboard/commands` với `X-Command-Secret`. Đường này không dùng tài khoản người dùng: lệnh đến từ một máy chủ, không từ trình duyệt đã đăng nhập hai lớp. Nó chỉ làm được đúng một việc — đổi trạng thái một mẻ — và **đi qua đúng bảng chuyển trạng thái** mà nút bấm trên web dùng ([`services/batch_state.py`](backend/app/services/batch_state.py)), nên dashboard không có đường tắt nào mà web không có.

`WEB_THINGSBOARD_COMMAND_SECRET` để trống nghĩa là **tắt hẳn** endpoint (trả 503), không phải chấp nhận mọi lời gọi — một cấu hình thiếu không được biến thành cánh cửa mở.

### Bật ThingsBoard

1. Trong ThingsBoard tạo một device cho web này, lấy **access token** của nó.
2. Điền vào `web/.env`:

```bash
WEB_THINGSBOARD_ENABLED=true
WEB_THINGSBOARD_BASE_URL=http://localhost:8080
WEB_THINGSBOARD_DEVICE_TOKEN=<access token của device>
WEB_THINGSBOARD_COMMAND_SECRET=<python -c "import secrets; print(secrets.token_urlsafe(32))">
```

3. Trên dashboard, dựng widget đọc các khoá `batch_status`, `correct_total`, `wrong_total`, `broken_total`, `total` (và `requested_count` nếu mẻ có số đích) và nút gọi `POST /api/thingsboard/commands` kèm header bí mật. Lệnh nhận được: `start`, `pause`, `stop` (→ Xong), `abort` (→ Huỷ); `pause` bị từ chối khi web có nối máy đếm.

Mặc định `WEB_THINGSBOARD_ENABLED=false`, nên không có ThingsBoard backend vẫn chạy bình thường và không gửi gì.

## Xác thực hai lớp

Mọi tài khoản người dùng đều phải qua **hai lớp**: mật khẩu, rồi mã TOTP 6 số từ ứng dụng xác thực (Google Authenticator, Aegis, 1Password…).

```
POST /api/auth/login            mật khẩu  → mfa_token (5 phút), KHÔNG có access token
POST /api/auth/login/verify     mã TOTP   → access token (30 phút)
POST /api/auth/login/recovery   mã dự phòng → access token
```

Các tính chất được ràng buộc bằng kiểm thử:

- **Bước mật khẩu không bao giờ trả access token.** Nó trả `mfa_token` mang `kind="mfa"`, và `mfa_token` bị từ chối ở mọi API nghiệp vụ. Ngược lại access token không dùng được cho bước ghi danh.
- **Một mã TOTP chỉ dùng được một lần.** Backend lưu *bước thời gian mà mã thật sự thuộc về* (không phải bước của đồng hồ hiện tại), nên mã bị nhìn thấy không phát lại được, mà mã kế tiếp trong cùng 30 giây vẫn dùng bình thường.
- **Chưa ghi danh 2FA thì không vào được gì.** Tài khoản mới đăng nhập lần đầu bị đưa vào luồng ghi danh; không có đường nào phát access token trước khi `totp_enabled` bật (trừ khi tắt 2FA để chạy thử, xem dưới).
- **8 mã dự phòng**, mỗi mã một lần, chỉ hiện đúng một lần lúc ghi danh, trong DB chỉ lưu dạng bcrypt.
- **Sai mật khẩu 5 lần** → khoá tạm 15 phút (HTTP 423).
- **Đổi mật khẩu hoặc bị vô hiệu → token cũ hết hiệu lực ngay**, không đợi hết hạn (`token_version` được ký vào token).
- Mất thiết bị và hết mã dự phòng: admin khác gọi `POST /api/users/{id}/reset-totp`. Admin **không tự** đặt lại 2FA, tự hạ vai trò hay tự vô hiệu tài khoản của mình — để không ai khoá hết đường vào hệ thống.

### Tắt 2FA khi chạy thử (`WEB_MFA_ENABLED`)

Lúc phát triển, có thể đặt `WEB_MFA_ENABLED=false` trong `web/.env` rồi khởi động lại backend: đăng nhập chỉ cần mật khẩu, `POST /api/auth/login` trả `stage: "authenticated"` kèm `access_token`. **Bản chạy thật phải để `true`** (mặc định, kể cả khi không có dòng này).

- Mật khẩu, khoá tạm sau 5 lần sai và thu hồi token vẫn như cũ. Tài khoản máy vẫn không đăng nhập bằng mật khẩu được.
- Backend ghi cảnh báo vào log lúc khởi động khi 2FA đang tắt.
- Token cấp lúc tắt được ký `mfa: false`. Bật lại 2FA thì mọi token đó bị từ chối ngay (401), người dùng phải đăng nhập lại đủ hai lớp. Token đã qua hai lớp thì vẫn dùng được khi tắt.

### Tài khoản máy dùng API key, không dùng TOTP

Thiết bị đẩy kết quả soi viên / tải OTA (Raspberry Pi, vai trò `machine`) và máy GPU huấn luyện tự động (vai trò `trainer`) không gõ được mã luân phiên. Nên hai vai trò này xác thực bằng `X-API-Key` thay vì hai lớp. Đánh đổi được bù lại bằng phạm vi hẹp:
- **`machine` (Raspberry Pi):** chỉ ghi sự kiện đếm/kết quả khay, hỏi bản model mới nhất (`/api/device/model/latest`), tải gói `.tar.gz` và báo cáo trạng thái OTA (`/api/device/model/report`).
- **`trainer` (Máy train GPU):** chỉ nhận yêu cầu train (`/api/training-jobs/claim`), kiểm tra job còn hiệu lực (`/status`), tải `dataset.zip`, và nộp gói `.tar.gz` đã đóng gói (tự lưu ở trạng thái `draft`, không thể tự xuất bản).

Key chỉ hiện một lần lúc phát; phát key mới làm key cũ hết hiệu lực ngay.

## Thông báo trong ứng dụng và toast

Hai thứ khác nhau, cùng hiện ở một góc màn hình:

- **Toast** là kết quả tức thì của một thao tác (đã lưu, lỗi). Trang nào cũng gọi `useToast()`
  ([`lib/toast.tsx`](frontend/src/lib/toast.tsx)); toast tự tắt sau 6 giây (lỗi: 10 giây), rê chuột
  vào thì dừng đếm. Lỗi *tải trang* vẫn là `Alert` nằm trong trang, vì nó phải còn đó để đọc lại.
- **Thông báo** là sự kiện hệ thống, lưu trong CSDL và nằm trong chuông ở thanh trên. Thông báo mới
  cũng hiện thành toast — trừ việc do chính người đang xem vừa làm, vì trang đã tự báo rồi.

| Sự kiện | Ai nhận |
|---|---|
| Admin tạo / huỷ yêu cầu train | mọi admin |
| Máy GPU nhận việc train | riêng người đã yêu cầu |
| Train xong (có bản nháp) / train thất bại | mọi admin |
| Xuất bản một phiên bản AI | mọi người dùng |
| **Raspberry Pi đã nhận và áp dụng model** | mọi người dùng |
| Pi cập nhật model thất bại / quay về bản cũ | mọi admin |
| Máy đếm tự kết thúc mẻ | mọi người dùng |
| Admin lưu cấu hình máy | mọi admin |
| Admin xoá gói model | mọi người dùng |

Ba điều được ràng buộc bằng kiểm thử (`test_notifications.py`):

- **Thông báo ghi cùng giao dịch với sự kiện.** `notify()` không tự commit; sự kiện bị từ chối thì
  không có thông báo nào về một việc đã không xảy ra.
- **Pi báo cáo lặp lại không sinh thông báo trùng.** Updater trên Pi gọi `/device/model/report`
  theo chu kỳ; chỉ khi trạng thái hoặc phiên bản thực sự đổi mới có thông báo.
- **Trạng thái «đã đọc» là của từng người**, kể cả với thông báo phát chung; tài khoản mới không
  thấy thông báo phát chung có từ trước khi nó được tạo.

Backend không có kênh đẩy: giao diện hỏi `GET /api/notifications?after_id=…` mỗi 10 giây (tab ẩn
thì nghỉ), nên một thông báo đến trễ tối đa chừng đó.

Ngoài thông báo, trang **Phiên bản AI** tự hỏi trạng thái model Pi đang báo (`GET /api/machine`, trường
`model`) và bật toast "Máy đếm báo kết quả cập nhật model" khi Pi có kết quả mới mà server không có
thông báo: không có bản mới, hoãn vì đang chạy mẻ, nạp lỗi. Vừa xuất bản / bấm **Cập nhật lại máy**
(trong 2 phút) hoặc khi Pi đang cập nhật thì hỏi 2 giây một lần, còn lại 15 giây. Bảng thiết bị tự làm mới
5 giây một lần khi có Pi đang tải / kiểm tra. Pi đổi bản thành công thì đã có thông báo
"Raspberry Pi đã nhận model mới" nên trang không toast lần nữa.

## Cấu hình máy (Raspberry Pi)

Trang **Cấu hình máy** (chỉ admin) sửa `hardware.json`, `process.json` và `camera.json` trên Pi
(chương trình `hardware-pi4/stepper1_servo2_cam.py`) qua `WEB_MACHINE_URL=http://<ip-pi>:5000`. Web **không** giữ bản sao nào của cấu hình hay của bảng giới hạn: Pi gửi lên cả
giá trị lẫn mô tả từng ô nhập, trang chỉ vẽ lại, và Pi là nơi quyết định giá trị có hợp lệ không
(xem [`hardware-pi4/API.md`](../hardware-pi4/API.md)). Pi từ chối thì lỗi hiện đúng ở ô đó.

Bản máy servo 2 có 1 động cơ bước nên ô chân GPIO chỉ hiện "Động cơ 1" (Pi khai báo `motors`), cùng
nhóm Servo 2 (chân, góc khay 1 / khay 2, tốc độ). Nhóm Camera lưu xong có hiệu lực ngay, kèm ảnh xem
trước camera; người vận hành cũng xem được camera bằng nút **Xem camera** ở trang mẻ.

Cấu hình phần cứng chỉ có hiệu lực sau khi **chạy lại chương trình trên Pi** — trang hiện một dải
nhắc cho tới khi việc đó được làm. Web chưa tự khởi động lại chương trình trên Pi được.

## Phân quyền

| | viewer | operator | machine | trainer | admin |
|---|:--:|:--:|:--:|:--:|:--:|
| Xem mẻ, mẫu chuẩn, lần chạy AI | ✅ | ✅ | ❌ | ❌ | ✅ |
| Tạo mẻ, đổi trạng thái mẻ | ❌ | ✅ | ❌ | ❌ | ✅ |
| Ghi kết quả khay / ảnh khay, báo máy xong mẻ (`/finish`), sự kiện từng viên | ❌ | ✅ | ✅ | ❌ | ❌ |
| Xem trạng thái máy đếm | ✅ | ✅ | ❌ | ❌ | ✅ |
| Gửi lại ảnh từ máy, xem camera | ❌ | ✅ | ❌ | ❌ | ✅ |
| Cấu hình máy, Cập nhật lại máy | ❌ | ❌ | ❌ | ❌ | ✅ |
| Tải gói model OTA đã xuất bản & báo cáo trạng thái Pi | ❌ | ❌ | ✅ | ❌ | ❌ |
| Nhận job train GPU, tải `dataset.zip` & nộp gói `.tar.gz` (draft) | ❌ | ❌ | ❌ | ✅ | ❌ |
| Tạo mẫu chuẩn (kèm ảnh), tạo/hủy yêu cầu train, tải lên/xuất bản OTA | ❌ | ❌ | ❌ | ❌ | ✅ |
| Quản trị tài khoản | ❌ | ❌ | ❌ | ❌ | ✅ |

Admin **không** mặc định đi qua mọi cổng: admin quản trị tài khoản, không phải người ghi kết quả soi viên. Giao diện có ẩn nút theo vai trò, nhưng đó chỉ để bớt rối mắt — quyết định thật nằm ở guard của từng route trong backend.

## Mẻ đếm chạy cùng máy đếm (Raspberry Pi)

Web nối máy đếm qua `WEB_MACHINE_URL=http://<ip-pi>:5000` (để trống = web chạy một mình, không gọi Pi).
Code ở [`services/machine.py`](backend/app/services/machine.py) và [`services/batch_state.py`](backend/app/services/batch_state.py):

1. **Bắt đầu** → web gọi `POST <pi>/api/start {"batch_id"}` **trước** khi đổi trạng thái. Pi không trả lời,
   đang chạy mẻ khác hoặc đang cập nhật model thì mẻ giữ `pending` và người bấm thấy lỗi.
2. Pi chạy chu trình 2 khay, mỗi khay gửi `PUT /api/batches/{id}/tray-results/{khay}` rồi ảnh
   `PUT …/image` (tài khoản `machine`, `X-API-Key`). Chỉ mẻ `running` nhận kết quả (khác → 409).
3. Pi gửi xong cả 2 khay → `POST /api/batches/{id}/finish`: mẻ sang `done` kèm thông báo "Máy đếm đã chạy
   xong mẻ". Người vận hành đã bấm Kết thúc / Huỷ trước đó thì 409, giữ quyết định của người.
4. **Kết thúc / Huỷ** trên web → đổi trạng thái ngay, rồi gọi `POST <pi>/api/stop` (Pi lỗi chỉ ghi log,
   không chặn người vận hành). Cả hai gọi cùng một lệnh trên Pi; khác nhau ở web: mẻ huỷ không tính
   thống kê và không nhận gửi bổ sung ảnh.
5. **Tạm dừng** bị từ chối khi có nối máy: chu trình trên Pi chưa dừng giữa chừng được.
6. Trang mẻ hỏi `GET /api/machine` (chuyển tiếp `GET <pi>/api/status`) mỗi 2,5 s khi mẻ chạy, 8 s khi
   chờ chạy, để hiện bước chu trình và trạng thái gửi từng khay. Khay có số lượng mà thiếu ảnh thì nút
   **Gửi lại ảnh từ máy** gọi `POST /api/machine/retry-image` (mẻ đang chạy hoặc đã xong). Nút **Xem camera**
   lấy ảnh qua `GET /api/machine/camera-preview`.
7. Mẻ vừa `done` / `aborted` mà Pi chưa chạy bản model đang phát hành thì web nhờ Pi cập nhật (xem
   "Train và phát hành model").

## Số viên của một mẻ

Máy Pi 2 khay gửi **kết quả theo khay** (`PUT /api/batches/{id}/tray-results/{khay}`): danh sách
nhãn và số viên, kèm danh sách từng viên. Khi nhận, backend đối chiếu từng nhãn với mẫu của mẻ
(`app/services/tray_verdict.py`) và **lưu** ba cột `correct` (đúng thuốc), `wrong` (sai thuốc),
`broken` (viên bể — Pi gộp viên model báo lỗi vào nhãn `broken`). Chi tiết mẻ trả `totals` là tổng
các khay; trang mẻ, thống kê, CSV và ThingsBoard đều đọc lại đúng các con số này, không nơi nào tự tính.

API sự kiện từng viên (`/api/batches/{id}/events`, xác nhận rơi `/drop`) là của thiết kế máy gạt
từng viên ban đầu; máy Pi 2 khay không gọi nó và nó không còn được cộng vào số viên của mẻ.

## Năm trạng thái của một mẻ

| Trạng thái | Nghĩa trong đời máy | Nhận kết quả khay? |
| --- | --- | --- |
| `pending` — Chờ chạy | Mẻ đã khai, chọn xong mẫu chuẩn, chưa bấm bắt đầu. | Không |
| `running` — Đang chạy | Máy đang lắc, chụp và gửi kết quả từng khay. | **Có** |
| `paused` — Tạm dừng | Người vận hành dừng giữa chừng (chỉ khi web không nối máy đếm). | Không |
| `done` — Xong | Kết thúc bình thường (người bấm, hoặc máy tự báo xong). **Số đếm dùng được.** | Không (chỉ nhận gửi bổ sung ảnh) |
| `aborted` — Đã huỷ | Kết thúc bất thường. **Số đếm bỏ đi.** | Không, vĩnh viễn |

Chỉ `running` mới ghi được kết quả khay (và sự kiện từng viên); trạng thái khác bị trả 409. Nên `paused` không phải nhãn trang trí — nó thật sự đóng cửa với thiết bị.

Cặp quan trọng nhất là `done` với `aborted`. Cả hai đều là "mẻ đã kết thúc", nhưng chúng trả lời một câu khác hẳn: **số đếm này có tin được không**. Một mẻ huỷ vì nghi ống kính mờ thì mấy viên đã đếm là rác; một mẻ xong thì số đó là thật. Người đọc lại lịch sử sau vài tháng cần phân biệt đúng chỗ đó, nên hai nhãn này không gộp được.

Đường đi hợp lệ nằm ở `ALLOWED_TRANSITIONS` trong [app/services/batch_state.py](backend/app/services/batch_state.py):

```
pending ─┬─> running <──> paused
         │      │           │
         │      └─────┬─────┘
         │            v
         └────────> done
         └────────> aborted  (từ pending, running hoặc paused)
```

Hai điều bảng này cố ý bắt buộc:

- **`paused` đi thẳng được sang `done`.** Tạm dừng chỉ có nghĩa là máy ngừng nhận viên, không phải là mẻ chưa được phép chốt. Người vận hành dừng lại xem khay, thấy đã đủ, thì phải kết thúc được ngay — bắt họ chạy tiếp rồi mới dừng được, hoặc huỷ cả mẻ để vứt số đã đếm, là hai lựa chọn đều sai.
- **`done` và `aborted` là hai cửa cuối.** Mẻ đã chốt thì không mở lại, vì số đếm của nó có thể đã được ghi đi nơi khác.

Nút bấm trên web và lệnh từ dashboard ThingsBoard đi qua đúng bảng này, không có đường tắt nào riêng cho dashboard.

## Mẻ đếm mở: không khai báo trước số viên

Mẻ không có số viên đích. Người vận hành chọn mẫu chuẩn, bấm bắt đầu, và mẻ đếm cho tới khi họ bấm kết thúc — không phải đoán trước sẽ đếm được bao nhiêu viên.

`requested_count` vẫn còn trong API và có thể để trống (`null`); khi để trống, telemetry **không** gửi khoá đó, nên widget trên dashboard không vẽ một thanh tiến độ không có mẫu số. Trước đây trường này bắt buộc nhưng không chặn gì cả — chạm tới số đó mẻ vẫn nhận tiếp sự kiện — nên nó chỉ là một con số để nhìn, và giao diện đã bỏ hẳn.

CSDL tạo trước thay đổi này cần chạy một lần (Windows: `.venv/Scripts/python`):

```bash
cd web/backend && .venv/bin/python migrations/001_requested_count_optional.py
```

Script dựng lại bảng `batches` cho `requested_count` nhận `NULL`; `users`, `targets` và `pill_events` không bị đụng tới nên tài khoản và mã TOTP còn nguyên. Chạy lại nhiều lần không sao.

Nâng cấp lên bản có chọn model nhận diện khi Train cũng cần chạy một lần (thêm cột `recognizer` vào `training_jobs`; thiếu cột thì `/api/training-jobs` lỗi 500):

```bash
cd web/backend && .venv/bin/python migrations/007_add_training_job_recognizer.py
```

**Nâng cấp DB cũ nói chung:** bảng mới do `create_all` tự tạo lúc khởi động, nhưng cột mới của bảng cũ thì không.
Chạy lần lượt các script trong `migrations/` (001 → 008, có hai file 007); chạy lại nhiều lần không sao. Riêng 4 cột
mới của `tray_results` (`objects_json`, `correct`, `wrong`, `broken`) backend tự thêm và tính bù lúc khởi động
(`app/schema_upgrade.py`), không cần chạy tay.

## Train và phát hành model (OTA)

Trang **Phiên bản AI** (chỉ admin). Code: [`api/training_jobs.py`](backend/app/api/training_jobs.py),
[`api/model_releases.py`](backend/app/api/model_releases.py), [`services/quality_gate.py`](backend/app/services/quality_gate.py),
[`services/model_sync.py`](backend/app/services/model_sync.py).

1. **Yêu cầu train**: admin chọn số phiên bản và model nhận diện. Số phiên bản phải mới
   ([`services/model_versions.py`](backend/app/services/model_versions.py)): không trùng bản đã có, bản đang
   train, bản đã từng train xong (kể cả khi gói đã xoá) hay bản Pi đang chạy / đang tải — dùng lại số cũ thì
   Pi so phiên bản sẽ bỏ qua bản mới. Trang gợi ý số kế tiếp.
2. **Máy GPU** (vai trò `trainer`, `model/scripts/train_worker.py`) nhận việc (`/claim`), tải `dataset.zip`,
   train, rồi nộp gói `.tar.gz` (`/complete`) → bản **nháp** + thông báo cho admin. Lỗi thì `/fail` kèm nhật ký.
   Nhật ký train xem được trong popup ở bảng lịch sử.
3. **Xuất bản** đi qua **Publish Quality Gate**: đọc `manifest.evaluation` của gói (accuracy, macro F1, F1
   từng lớp, số mẫu, chênh lệch so với bản đang chạy) theo ngưỡng `WEB_QUALITY_GATE_*` trong `config.py`.
   Không đạt thì không xuất bản được (gói `--demo` chỉ qua khi bật `WEB_QUALITY_GATE_ALLOW_DEMO_PUBLISH`).
   Xuất bản thì bản đang phát hành chuyển sang **lưu trữ**; xuất bản lại một bản lưu trữ là **rollback**.
4. **Báo Pi**: xuất bản xong web gọi `POST <pi>/api/update_model`. Pi bận (đang chạy mẻ hoặc đang cập nhật bản
   khác) hoặc mất kết nối → tự gọi lại ở nền ~10 phút (40 lần × 15 s); ngoài ra mẻ vừa kết thúc mà Pi chưa chạy
   bản đang phát hành thì web cũng nhờ Pi cập nhật. Nút **Cập nhật lại máy**
   (`POST /api/machine/update-model`) nhờ Pi cập nhật ngay.
5. **Pi báo về**: `ota_updater.py` trên Pi gọi `POST /api/device/model/report` (`downloading` → `verifying`
   → `applied` / `failed` / `rolled_back`), web lưu vào bảng thiết bị và tạo thông báo khi trạng thái đổi.
   Khung **Máy đếm báo trực tiếp** đọc `model` trong `GET /api/machine`: bản trên máy, bản đang dùng, kết quả
   lần cập nhật gần nhất (xem "Thông báo trong ứng dụng và toast").
6. **Xoá gói** để giải phóng ổ đĩa: không xoá được bản đang phát hành, bản Pi đang chạy hoặc đang tải.

Gói lưu ở `web/backend/storage/releases/` (không commit).

## Thống kê theo ngày, tuần, tháng

Trang **Thống kê** gộp số viên máy đếm được theo kỳ, và cho tải cùng bảng đó về
dạng CSV. Số viên lấy từ **kết quả khay** (`tray_results`) mà máy Pi 2 khay gửi: khi nhận
kết quả, backend đối chiếu nhãn với mẫu của mẻ (`app/services/tray_verdict.py`) và **lưu**
ba cột `correct` / `wrong` / `broken` (cùng `verdict` của từng viên). Trang mẻ, thống kê và
CSV chỉ đọc lại các cột này, không nơi nào tự tính. Lưu được vì kết luận không đổi: mẻ không
đổi được mẫu, mẫu không sửa được. Mỗi mẻ tính vào kỳ của ngày tạo mẻ; mẻ đã huỷ không tính.
DB cũ chưa có các cột này thì backend tự thêm và tính bù lúc khởi động (`app/schema_upgrade.py`).
Ba quyết định đáng nhớ:

**Mốc thời gian tính theo giờ Việt Nam, không phải UTC.** CSDL lưu mốc UTC; một
mẻ chạy lúc 06:00 ngày 28 giờ Việt Nam được ghi là 23:00 ngày 27 giờ UTC. Gộp
theo UTC thì số liệu của ca sáng rơi sang ngày hôm trước — bảng vẫn đầy số, vẫn
cộng đúng tổng, chỉ có điều đặt nhầm dòng. Dùng offset cố định `+07:00` chứ
không dùng `zoneinfo`: Việt Nam không có giờ mùa hè và giữ UTC+7 từ 1975, nên
offset cố định là đúng tuyệt đối ở đây, lại không kéo theo gói `tzdata` mà
Windows không có sẵn.

**Kỳ không có số liệu vẫn có mặt trong bảng.** Một bảng nhảy từ ngày 12 sang
ngày 15 khiến người đọc tưởng ngày 13, 14 mất dữ liệu, trong khi thật ra máy
không chạy. Những dòng đó được làm mờ, không bị bỏ đi.

**File CSV mở đầu bằng BOM.** Excel trên Windows không tự đoán ra UTF-8; thiếu
BOM thì "Viên bể" mở ra thành chữ lỗi. Trình đọc khác bỏ qua byte này.

Gộp bằng Python chứ không bằng SQL. Số sự kiện của một đồ án có quy mô nghìn, và
một câu `GROUP BY` có dịch múi giờ sẽ khác nhau giữa SQLite và Postgres. Nếu sau
này dữ liệu lên hàng triệu dòng thì `services/stats.py` là chỗ phải viết lại.

## Logic ba nhãn không được viết lại ở đây

Phần này chỉ dùng cho API sự kiện từng viên (thiết kế máy gạt từng viên); máy Pi 2 khay không đi qua
`decide`, đúng / sai / bể của nó do `app/services/tray_verdict.py` tính (xem "Số viên của một mẻ").

`ACCEPTED` / `DEFECTIVE` / `WRONG_DRUG` do [`model/src/common/decision_simulator.py`](../model/src/common/decision_simulator.py) quyết định. Backend nạp đúng file đó theo đường dẫn ([`app/services/decision.py`](backend/app/services/decision.py)) và chỉ gọi `decide`. Bản sao thứ hai của logic này sẽ lệch khỏi bản đã có kiểm thử, nên không có bản sao nào.

Hệ quả: `GET /api/health` trả `decision_logic` khác `"ok"` nếu không tìm thấy file, và API ghi sự kiện trả **503** thay vì tự đoán một nhãn.

## Cấu trúc

```
web/
├── .env.example
├── backend/            FastAPI + SQLAlchemy
│   ├── app/
│   │   ├── api/        routes + deps.py (xác định người gọi, guard theo vai trò)
│   │   ├── core/       security.py: bcrypt, JWT, TOTP, API key
│   │   ├── models/     ORM: User, RecoveryCode, Target, TargetImage, Batch, PillEvent, TrayResult,
│   │   │               ModelRelease, DeviceOtaStatus, TrainingJob, Notification
│   │   ├── schemas/    pydantic request/response
│   │   ├── services/   auth, batch_state (chuyển trạng thái mẻ), machine (gọi Pi), model_sync (báo Pi
│   │   │               cập nhật model), model_versions, quality_gate, tray_verdict (đúng/sai/bể), stats,
│   │   │               notifications, thingsboard, decision (nạp từ nhánh AI), ai_runs
│   │   ├── schema_upgrade.py  thêm cột mới cho DB cũ lúc khởi động (+ tính bù kết luận khay)
│   │   ├── config.py
│   │   ├── db.py
│   │   └── main.py
│   ├── scripts/        create_admin.py, seed_demo.py
│   ├── migrations/     001..008 (có hai file 007): cột mới cho DB cũ; thêm Alembic khi schema ổn định
│   └── tests/
└── frontend/           Vite + React + TypeScript
    └── src/
        ├── styles/     tokens.css (màu, khoảng cách, bóng), base, layout,
        │               components — không có hex rời rạc ngoài tokens.css
        ├── components/ ui.tsx (Card, Badge, Tile, Alert…), MachinePanel (máy đếm ở trang mẻ),
        │               TrayPills (từng viên, khung trên ảnh khay), CameraPreview, AuthImage,
        │               RetryImageButton, PillChart, NotificationBell, UserMenu, Icon
        ├── lib/        api.ts, auth.tsx (AuthProvider, RoleGate), notifications.tsx, toast.tsx,
        │               sharedImage.ts (ảnh cần đăng nhập tải một lần dùng chung), date.ts, format.ts
        └── pages/      LoginPage, BatchesPage, BatchDetailPage, StatsPage, TargetsPage,
                        ModelReleasesPage, MachineConfigPage, UsersPage
```

## Giao diện

Menu bên trái chia hai nhóm — **Vận hành** (Mẻ đếm, Thống kê, Mẫu chuẩn) và **Quản trị** (Phiên bản AI, Cấu hình máy, Tài khoản; chỉ admin thấy). Dưới 880px menu thu thành ngăn trượt mở bằng nút ở thanh trên. Tài khoản và nút đăng xuất nằm trong menu người dùng ở góc phải.

Màu lấy từ bảng đã kiểm định cho trực quan hoá dữ liệu: bốn màu trạng thái (good / warning / serious / critical) dùng cho đúng thuốc / sai thuốc / viên bể và trạng thái mẻ, **mỗi màu luôn đi kèm icon và nhãn chữ** nên không bao giờ để màu tự mang nghĩa. Chế độ tối là một bộ giá trị chọn riêng cho nền tối, không phải đảo ngược tự động.

Dòng «Nguyên mẫu kỹ thuật — không dùng cho thuốc thật» không hiện trong giao diện; nó nằm ở README này và ở [đề tài gốc](../DeTai/de-tai-may-dem-va-loai-vien-loi-ai.md).

## Chạy backend

```bash
cd web/backend
python -m venv .venv
.venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Tạo `web/.env` với khoá ký. **Bước này bắt buộc** — thiếu `WEB_SECRET_KEY` thì backend không khởi động, cố ý như vậy để không ai chạy thật với một khoá đoán được:

```bash
cp web/.env.example web/.env
python -c "import secrets; print(secrets.token_urlsafe(48))"   # dán vào WEB_SECRET_KEY
```

Tạo admin đầu tiên (mật khẩu nhập ẩn, không qua tham số dòng lệnh để không vào history của shell):

```bash
cd web/backend && .venv/Scripts/python scripts/create_admin.py --username admin
```

Chạy:

```bash
cd web/backend && .venv/Scripts/python -m uvicorn app.main:app --reload --port 8000
```

- API docs: http://127.0.0.1:8000/docs
- Kiểm tra nạp được logic AI: http://127.0.0.1:8000/api/health

Lần đăng nhập đầu của admin sẽ vào luồng ghi danh TOTP và trả về 8 mã dự phòng — lưu lại ngay, chúng không hiện lại.

Bảng được tạo lúc khởi động cho bản demo. Khi schema ổn định thì chuyển sang Alembic trong `migrations/`.

### Cho Raspberry Pi kết nối qua mạng LAN

Lệnh ở trên chỉ nhận kết nối trên chính máy chạy backend (`127.0.0.1`).
Để Pi hoặc máy khác cùng mạng gọi API, dừng backend bằng `Ctrl+C`, rồi chạy
trong thư mục `web/backend`:

```bash
# Linux/macOS
.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

```powershell
# Windows
.venv/Scripts/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

`0.0.0.0` là địa chỉ lắng nghe, không phải địa chỉ để Pi gọi. Pi phải dùng IP
LAN của máy chạy backend, ví dụ `http://192.168.1.95:8000` (thay bằng IP thực
cùng mạng với Pi). Thử mở `http://<IP-may-backend>:8000/docs` từ Pi để kiểm tra.
Nếu không kết nối được, kiểm tra hai máy cùng mạng và firewall cho phép TCP
cổng 8000. Các lệnh này không dùng `--reload`; chỉ thêm cờ đó khi phát triển.
Frontend chạy trên cùng máy vẫn dùng proxy `127.0.0.1:8000` như cũ.

Chiều ngược lại (web gọi Pi: bắt đầu / dừng mẻ, trạng thái, cấu hình, cập nhật model) cần thêm vào `web/.env`
rồi khởi động lại backend:

```bash
WEB_MACHINE_URL=http://<ip-pi>:5000        # phải có http://; để trống = không nối máy
WEB_MACHINE_TIMEOUT_SECONDS=5
```

Pi cần một tài khoản vai trò `machine` (tạo ở trang Tài khoản, bấm phát API key) để gửi kết quả và tải model.

### Dữ liệu mẫu để xem giao diện

Giao diện khi chưa có mẻ nào chỉ là những ô trống. `seed_demo.py` nạp năm mẻ ở năm trạng thái khác nhau — đang chạy, xong, tạm dừng, đã huỷ, chờ chạy — để xem máy vận hành ra sao khi có dữ liệu:

```bash
cd web/backend && .venv/Scripts/python scripts/seed_demo.py --reset
```

Nhãn của từng viên **không bịa**: mọi quan sát đều chạy qua đúng `decision_simulator.decide()` của nhánh AI, nên nhãn và lý do hiện ra giống hệt lúc máy chạy thật. Chỉ tên mẫu chuẩn, tên người vận hành và mốc thời gian là dựng sẵn.

> **Lưu ý:** `seed_demo.py` vẫn dựng dữ liệu theo **sự kiện từng viên** (`pill_events`, thiết kế máy gạt từng viên ban đầu). Trang mẻ và thống kê giờ đọc **kết quả khay** (`tray_results`), nên mẻ mẫu hiện trạng thái và lịch sử nhưng không có số viên. Muốn thấy số liệu thì chạy một mẻ với máy Pi (hoặc gửi `PUT /api/batches/{id}/tray-results/{khay}`).

`--reset` xoá mẻ, sự kiện và mẫu chuẩn đang có; tài khoản thì không đụng tới. Thêm `--with-demo-account` nếu cần một tài khoản vận hành để đăng nhập xem — mật khẩu sinh ngẫu nhiên và in ra một lần. **Đừng dùng cờ đó trên máy chạy thật**: đó là một tài khoản có quyền ghi kết quả đếm.

## Chạy frontend

```bash
cd web/frontend
npm install
npm run dev
```

Mở http://localhost:5173. Vite proxy `/api` sang `http://127.0.0.1:8000`, nên không cần cấu hình CORS khi phát triển.

## Kiểm thử

```bash
cd web/backend
.venv/Scripts/python -m pytest
```

Các kiểm thử bám vào những ràng buộc dễ bị phá khi sửa về sau:

- **Xác thực** (`test_auth.py`): mật khẩu một mình không mở được gì, `mfa_token` không gọi được API nghiệp vụ, mã TOTP không phát lại được nhưng mã kế tiếp vẫn dùng được, mã dự phòng chỉ một lần, khoá tài khoản sau 5 lần sai, đổi mật khẩu thu hồi token cũ.
- **Phân quyền** (`test_authorization.py`): mọi endpoint từ chối gọi vô danh, viewer không ghi được, operator không quản trị tài khoản, admin không ghi kết quả soi viên, tài khoản máy chỉ ghi được kết quả, key cũ hết hiệu lực sau khi phát key mới, admin không tự khoá mình ra ngoài.
- **ThingsBoard** (`test_thingsboard.py`): tắt mặc định thì không gửi gì, nhận kết quả khay thì gửi `correct_total`/`wrong_total`/`broken_total`/`total` đã lưu, ThingsBoard sập không làm hỏng mẻ đang chạy, thiếu bí mật thì kênh lệnh đóng chứ không mở, lệnh từ dashboard theo đúng bảng chuyển trạng thái của web.
- **Kết quả khay** (`test_tray_results.py`): gửi lại thay chứ không cộng dồn, chỉ mẻ `running` nhận, khay 1–2, khay trống, ảnh (định dạng, dung lượng, nhận khi mẻ đã xong, không nhận khi huỷ), từng viên và khung hỏng không làm mất số lượng, backend lưu đúng / sai / bể, DB cũ được thêm cột và tính bù.
- **Máy đếm** (`test_machine.py`): Bắt đầu phải được Pi nhận, Pi lỗi thì mẻ giữ chờ chạy, dừng vẫn được khi Pi mất kết nối, tạm dừng bị chặn khi nối máy, máy tự kết thúc mẻ, gửi lại ảnh.
- **Báo Pi cập nhật model** (`test_model_sync.py`): xuất bản báo Pi ngay, Pi bận thì cập nhật khi hết mẻ, gọi lại ở nền khi Pi đang cập nhật / mất kết nối, mỗi lúc một luồng.
- **OTA và train** (`test_model_ota.py`, `test_ota_dedupe.py`, `test_quality_gate.py`, `test_training_jobs.py`, `test_train_worker.py`): cổng chất lượng, Pi báo cáo trạng thái, không trùng thông báo, vòng đời yêu cầu train.
- **Luồng sự kiện từng viên** (`test_batch_flow.py`, thiết kế máy gạt từng viên): danh tính chưa xác minh ra `WRONG_DRUG`, không xác nhận rơi khi chưa được phép thả, không ghi sự kiện khi mẻ không `running`, không nhảy trạng thái tuỳ ý; chi tiết mẻ trả `totals` từ kết quả khay.
- **Thống kê** (`test_stats.py`): mẻ tạo lúc 23:30 UTC thuộc về ngày hôm sau theo giờ Việt Nam, kỳ rỗng vẫn có mặt, tuần bắt đầu thứ Hai, chia đúng thuốc / sai thuốc / viên bể theo mẫu của mẻ, mẻ huỷ không tính, dòng tổng bằng tổng các dòng, khoảng ngược hoặc quá rộng bị từ chối, file CSV có BOM và cùng cột với màn hình.
- **Thông báo** (`test_notifications.py`), **tắt 2FA khi chạy thử** (`test_mfa_switch.py`), **hồ sơ / email** (`test_profile.py`), **mẫu chuẩn kèm ảnh** (`test_target_images.py`), **chọn model nhận diện khi train** (`test_training_recognizer.py`), **health** (`test_health.py`).
- **Lỗi kiểm tra trường** (`test_validation.py`): `detail` luôn là chuỗi chứ không phải mảng, tên trường hiện bằng nhãn người đọc hiểu, JSON hỏng không bịa ra tên trường.

## API

| Method | Đường dẫn | Quyền | Việc |
|---|---|---|---|
| GET | `/api/health` | công khai | trạng thái backend và việc nạp logic AI |
| POST | `/api/auth/login` | công khai | lớp một; trả `mfa_token` |
| POST | `/api/auth/login/verify` | `mfa_token` | lớp hai; trả access token |
| POST | `/api/auth/login/recovery` | `mfa_token` | lớp hai bằng mã dự phòng |
| POST | `/api/auth/totp/enroll` | `mfa_token` | sinh secret để ghi danh |
| POST | `/api/auth/totp/confirm` | `mfa_token` | bật 2FA, trả mã dự phòng |
| GET | `/api/auth/me` | đã đăng nhập | thông tin tài khoản hiện tại |
| PATCH | `/api/auth/me` | đã đăng nhập | tự cập nhật email liên hệ |
| POST | `/api/auth/password` | đã đăng nhập | đổi mật khẩu, thu hồi token cũ |
| GET POST | `/api/users` | admin | danh sách / tạo tài khoản |
| PATCH | `/api/users/{id}` | admin | đổi vai trò, vô hiệu |
| POST | `/api/users/{id}/reset-totp` | admin | buộc ghi danh 2FA lại |
| POST | `/api/users/{id}/rotate-api-key` | admin | phát API key mới cho tài khoản máy |
| GET | `/api/targets` | xem | danh sách mẫu chuẩn |
| GET | `/api/targets/{id}` | xem | một mẫu chuẩn |
| POST | `/api/targets` | admin | thêm mẫu chuẩn |
| POST | `/api/targets/with-images` | admin | thêm mẫu chuẩn kèm ảnh mẫu để train |
| GET POST | `/api/batches` | xem / operator | danh sách / tạo mẻ |
| GET | `/api/batches/{id}` | xem | chi tiết mẻ kèm `totals` (đúng / sai / bể từ kết quả khay) |
| PATCH | `/api/batches/{id}/status` | operator | start / pause / done / abort |
| POST | `/api/batches/{id}/finish` | machine / operator | máy báo đã chạy xong và gửi đủ kết quả khay -> mẻ "Xong" |
| GET | `/api/batches/{id}/events` | xem | sự kiện từng viên (thiết kế máy gạt từng viên; máy Pi 2 khay không dùng) |
| POST | `/api/batches/{id}/events` | machine / operator | ghi quan sát; chạy `decide` (như trên) |
| PATCH | `/api/batches/{id}/events/{event_id}/drop` | machine / operator | cảm biến xác nhận viên đã rơi (như trên) |
| GET | `/api/batches/{id}/tray-results` | xem | kết quả các khay, kèm `correct` / `wrong` / `broken` và từng viên |
| PUT | `/api/batches/{id}/tray-results/{khay}` | machine / operator | gửi kết quả khay 1–2 (+ `objects` từng viên); backend tính và lưu đúng/sai/bể |
| GET PUT | `/api/batches/{id}/tray-results/{khay}/image` | xem / machine, operator | xem / gửi ảnh chốt khay (ảnh gốc, web tự vẽ khung) |
| POST | `/api/thingsboard/commands` | bí mật chia sẻ | lệnh `start` / `pause` / `stop` (→ Xong) / `abort` (→ Huỷ) từ dashboard |
| GET | `/api/notifications` | xem | thông báo của mình, kèm số chưa đọc |
| POST | `/api/notifications/{id}/read`, `/read-all` | xem | đánh dấu đã đọc |
| GET | `/api/machine` | xem | trạng thái máy đếm (chu trình, kết quả khay, `model` Pi đang dùng) |
| POST | `/api/machine/retry-image` | operator | nhờ Pi gửi lại ảnh chốt khay bị lỗi |
| POST | `/api/machine/update-model` | admin | nhờ Pi cập nhật model ngay (nút "Cập nhật lại máy") |
| GET | `/api/machine/camera-preview` | operator | ảnh camera hiện tại của Pi (`?overlay=true` vẽ khung predict) |
| GET | `/api/machine/config` | admin | cấu hình đang lưu trên Pi và mô tả từng ô |
| PUT | `/api/machine/config/{hardware\|process\|camera}` | admin | lưu, hoặc `{"reset": true}` để về mặc định |
| GET | `/api/stats` | xem | gộp theo ngày / tuần / tháng |
| GET | `/api/stats/export.csv` | xem | cùng bảng đó, tải về dạng CSV |
| GET | `/api/ai-runs` | xem | các lần chạy trong `model/runs/pipeline/` |
| GET | `/api/ai-runs/{name}/events` | xem | `events.jsonl` của một lần chạy |
| GET POST | `/api/training-jobs` | admin | danh sách (phân trang `before_id`) / gửi yêu cầu train GPU |
| GET | `/api/training-jobs/{id}` | admin | một yêu cầu train (kèm nhật ký đầy đủ) |
| POST | `/api/training-jobs/{id}/cancel` | admin | hủy yêu cầu train đang `pending`/`running` |
| POST | `/api/training-jobs/claim` | trainer | worker GPU nhận yêu cầu train kế tiếp |
| GET | `/api/training-jobs/{id}/status` | trainer (sở hữu job) | kiểm tra trạng thái job (dừng tiến trình GPU khi bị hủy) |
| GET | `/api/training-jobs/{id}/dataset.zip` | trainer (sở hữu job) | tải bộ ảnh mẫu & `dataset_manifest.json` |
| POST | `/api/training-jobs/{id}/complete` | trainer (sở hữu job) | nộp gói `.tar.gz` tạo bản nháp OTA |
| POST | `/api/training-jobs/{id}/fail` | trainer (sở hữu job) | báo lỗi huấn luyện kèm nhật ký |
| GET POST | `/api/model-releases` | admin | danh sách phiên bản (phân trang `before_id`) / tải lên thủ công |
| POST | `/api/model-releases/{id}/publish` | admin | xuất bản / rollback (qua Publish Quality Gate) |
| DELETE | `/api/model-releases/{id}` | admin | xoá gói (không phải bản đang phát hành / Pi đang chạy / đang tải) |
| GET | `/api/model-releases/devices` | admin | trạng thái cập nhật OTA của các Raspberry Pi |
| GET | `/api/device/model/latest` | machine | Pi kiểm tra bản model đang xuất bản |
| GET | `/api/device/model/{version}/download` | machine | Pi tải gói `.tar.gz` kèm header `X-Model-SHA256` |
| POST | `/api/device/model/report` | machine | Pi báo cáo trạng thái OTA (`applied`/`failed`/`rolled_back`…) |

Cột quyền: **xem** = viewer, operator, admin (tài khoản `machine` / `trainer` bị 403); **đã đăng nhập** = mọi tài khoản người dùng.

`/api/ai-runs` **không có trang giao diện** — hai endpoint này còn đó để gọi trực tiếp khi cần, nhưng không hiện trong menu. Chúng đọc `model/runs/`, thư mục không commit lên Git, nên trên máy chưa chạy thí nghiệm kết quả sẽ trống.

### Hình dạng của một lỗi

`detail` **luôn là một chuỗi tiếng Việt**, ở mọi mã lỗi. Đây là một cam kết,
không phải chuyện tình cờ: frontend làm `new ApiError(body.detail)`, nên nếu
có endpoint nào trả `detail` dạng mảng thì màn hình sẽ hiện `[object Object]`
— hỏng mà không hề báo hỏng.

Lỗi kiểm tra từng trường (422) do pydantic sinh ra trước khi request vào tới
code của backend, nên chúng được gom lại trong `app/api/validation.py`:

```json
{
  "detail": "Tên đăng nhập: chưa điền; Mật khẩu: chưa điền",
  "errors": [{"type": "missing", "loc": ["body", "username"], "msg": "Field required"}]
}
```

`errors` giữ nguyên cấu trúc gốc của pydantic để gỡ rối; `detail` là câu cho
người dùng đọc. Kiểu lỗi nào chưa có câu tiếng Việt thì rơi về `msg` gốc —
thiếu dấu còn hơn bịa ra một câu sai nghĩa.

## Giới hạn đã biết

- **Token nằm trong `localStorage`.** Đủ cho bản demo, nhưng một lỗi XSS trên trang này sẽ đọc được token. Chạy thật nên chuyển sang cookie `HttpOnly` kèm chống CSRF.
- **Không có refresh token.** Hết 30 phút là phải đăng nhập lại cả hai lớp.
- **Chưa có QR code** cho lúc ghi danh; giao diện hiện khoá dạng chữ và đường dẫn `otpauth://` để dán vào ứng dụng xác thực.
- **Giới hạn số lần thử tính theo tài khoản**, chưa tính theo IP, nên chưa chặn được việc rải mật khẩu qua nhiều tài khoản.
- **Chưa có nhật ký kiểm toán** (ai đăng nhập lúc nào, ai đổi gì) ngoài `last_login_at`.
- **Tích hợp ThingsBoard chưa chạy thử với một ThingsBoard thật.** Kiểm thử dùng transport giả, nên hình dạng payload và luồng lệnh đã được khoá lại, nhưng việc dashboard hiển thị đúng thì phải dựng instance mới biết.
- Telemetry đẩy khi đổi trạng thái mẻ và khi nhận kết quả khay, chưa có hàng đợi hay gửi lại khi hỏng — mất mạng lúc nào thì dashboard thiếu nhịp đó cho tới lần kế tiếp.
- Ảnh từng viên là ảnh cắt từ ảnh chốt khay ngay trên trình duyệt (theo `bbox` máy gửi), không lưu riêng từng ảnh.
- Chưa có Alembic (cột mới do `app/schema_upgrade.py` thêm lúc khởi động).
- Giao diện chưa có kiểm thử tự động; các màn hình được xem bằng tay ở cả chế độ sáng, tối và bề rộng điện thoại.
