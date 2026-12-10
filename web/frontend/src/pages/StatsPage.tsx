import { useCallback, useEffect, useState } from 'react'

import { Icon } from '../components/Icon'
import { PillChart } from '../components/PillChart'
import { Alert, Card, EmptyState, Field, PageHeader, Tile } from '../components/ui'
import { api, type StatsPeriod, type StatsResponse } from '../lib/api'
import { useToast } from '../lib/toast'

const VERDICTS = [
  { key: 'correct', label: 'Đúng thuốc' },
  { key: 'wrong', label: 'Sai thuốc' },
  { key: 'broken', label: 'Viên hư' },
] as const
const PERIODS: { value: StatsPeriod; label: string }[] = [
  { value: 'day', label: 'Ngày' },
  { value: 'week', label: 'Tuần' },
  { value: 'month', label: 'Tháng' },
]

export function StatsPage() {
  const [period, setPeriod] = useState<StatsPeriod>('day')
  const [from, setFrom] = useState('')
  const [to, setTo] = useState('')
  const [data, setData] = useState<StatsResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [exporting, setExporting] = useState(false)
  const toast = useToast()
  const query = { period, from: from || undefined, to: to || undefined }

  const reload = useCallback(async () => {
    setLoading(true)
    try {
      setData(await api.getStats(query))
      setError(null)
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setLoading(false)
    }
  }, [period, from, to])

  useEffect(() => { void reload() }, [reload])

  async function exportCsv() {
    setExporting(true)
    try {
      const { blob, filename } = await api.downloadStatsCsv(query)
      save(blob, filename)
      toast.success(`Đã tải ${filename}.`)
    } catch (err) {
      toast.error((err as Error).message, { title: 'Không tải được file CSV' })
    } finally {
      setExporting(false)
    }
  }

  return (
    <div className="stack">
      <PageHeader
        title="Thống kê"
        description="Số viên máy đếm được theo kết quả khay, gộp theo ngày, tuần hoặc tháng (theo ngày tạo mẻ, giờ Việt Nam). Mẻ đã huỷ không tính."
        actions={<button className="btn" onClick={() => void exportCsv()} disabled={exporting || loading || !data}>{exporting ? <span className="spinner sm" /> : <Icon name="download" size={16} />}Xuất CSV</button>}
      />
      {error && <Alert variant="critical"><p>{error}</p></Alert>}

      <Card title="Khoảng thời gian">
        <div className="segmented" role="group" aria-label="Gộp theo">{PERIODS.map((item) => (
          <button key={item.value} type="button" className={period === item.value ? 'segment active' : 'segment'} aria-pressed={period === item.value} onClick={() => setPeriod(item.value)}>{item.label}</button>
        ))}</div>
        <div className="field-grid">
          <Field label="Từ ngày"><input type="date" value={from} max={to || undefined} onChange={(event) => setFrom(event.target.value)} /></Field>
          <Field label="Đến ngày"><input type="date" value={to} min={from || undefined} onChange={(event) => setTo(event.target.value)} /></Field>
        </div>
        <p className="hint">Để trống thì lấy khoảng gần nhất: 30 ngày, 12 tuần hoặc 12 tháng.{data && ` Đang xem ${formatDay(data.from)} – ${formatDay(data.to)}.`}</p>
      </Card>

      {loading && !data ? <div className="empty"><span className="spinner" /></div> : data && <>
        <Card title="Tổng cả khoảng"><div className="tiles">
          <Tile label="Đúng thuốc" value={data.totals.correct} status="good" sub="viên" dim={data.totals.correct === 0} />
          <Tile label="Sai thuốc" value={data.totals.wrong} status="critical" sub="viên" dim={data.totals.wrong === 0} />
          <Tile label="Viên hư" value={data.totals.broken} status="warning" sub="viên" dim={data.totals.broken === 0} />
          <Tile label="Tổng viên" value={data.totals.total} sub={`${data.totals.batches} mẻ`} />
        </div></Card>

        <Card title="Tổng số viên" description="Biểu đồ thể hiện toàn bộ kết quả phân tích trong từng kỳ.">
          {data.totals.total === 0 ? <EmptyState icon="chart" title="Chưa có viên nào trong khoảng này">Chọn khoảng khác, hoặc chạy một mẻ để có số liệu.</EmptyState> : <PillChart rows={data.rows} dimmed={loading} />}
        </Card>

        <section className="card"><div className="card-header"><div>
          <h2>Theo từng {PERIODS.find((item) => item.value === period)?.label.toLowerCase()}</h2>
          <p className="hint">{data.rows.length} kỳ</p>
        </div></div>
          <div className="table-wrap"><table><thead><tr>
            <th>Kỳ</th><th className="num">Số mẻ</th><th className="num">Tổng viên</th>
            {VERDICTS.map((item) => <th key={item.key} className="num">{item.label}</th>)}
          </tr></thead><tbody>
            {data.rows.map((row) => <tr key={row.key} className={row.total === 0 ? 'row-quiet' : undefined}>
              <td className="cell-strong">{row.label}</td><td className="num">{row.batches}</td><td className="num">{row.total}</td>
              {VERDICTS.map((item) => <td key={item.key} className="num">{row[item.key]}</td>)}
            </tr>)}
          </tbody><tfoot><tr>
            <td className="cell-strong">Tổng</td><td className="num">{data.totals.batches}</td><td className="num">{data.totals.total}</td>
            {VERDICTS.map((item) => <td key={item.key} className="num">{data.totals[item.key]}</td>)}
          </tr></tfoot></table></div>
        </section>
      </>}
    </div>
  )
}

function formatDay(iso: string): string {
  const [year, month, day] = iso.split('-')
  return `${day}/${month}/${year}`
}

function save(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  document.body.appendChild(link)
  link.click()
  link.remove()
  URL.revokeObjectURL(url)
}
