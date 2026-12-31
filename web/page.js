const calculators = await (await fetch('/calculators.json')).json()

const $ = (id) => document.getElementById(id)
const make = (tag, props = {}, ...children) => { const e = Object.assign(document.createElement(tag), props); e.append(...children); return e }
const input = (label, value, decimal) => {
  const e = make('input', { inputMode: decimal ? 'decimal' : 'numeric', value, autocomplete: 'off' })
  e.setAttribute('aria-label', label)
  e.dataset.decimal = decimal ? 1 : ''
  return e
}
const read = (e) => {
  let s = e.value.trim()
  if (/^\d{1,3}(,\d{3})+(\.\d+)?$/.test(s)) s = s.replaceAll(',', '')
  return (e.dataset.decimal ? /^(\d+\.?\d*|\.\d+)$/ : /^\d+$/).test(s) ? Number(s) : NaN
}

// Numbers. Powers use real superscript characters, so they survive being copied as plain text
const raised = (n) => make('span', { className: 'power', textContent: String(n).replace(/[-\d]/g, (c) => (c === '-' ? '⁻' : '⁰¹²³⁴⁵⁶⁷⁸⁹'[c])) })
const power = (x) => { const [m, e] = x.toExponential(2).split('e'); return [`${m} × 10`, raised(Number(e))] }
const size = Math.abs
const show = {
  n: (x) => (x !== 0 && (size(x) < 5e-5 || size(x) >= 1e7) ? power(x) : size(x) >= 1000 ? [x.toLocaleString('en', { minimumFractionDigits: 1, maximumFractionDigits: 1 })] : [x.toFixed(4)]),
  p: (x) => (x >= 1e-6 ? [x.toFixed(6)] : x >= 1e-300 ? power(x) : ['Below 10', raised(-300)]),
  i: (x) => [x.toLocaleString('en')],
  pc: (x) => [`${x.toFixed(2)}%`],
}
const cell = (x, kind) => (x === null ? [] : x === 'undefined' ? ['Undefined'] : x === 'infinite' ? ['Infinite'] : show[kind](x))

const home = 'Epi Info and StatCalc calculators in a browser | EpiNumerics'
let current, state, timer, slow, asked = 0, ready = false, failed = false, waiting = 'Getting the calculators ready. The first visit downloads about 30 MB. You can enter your numbers while you wait.'
const saved = {}
const worker = new Worker('/worker.js', { type: 'module' })
worker.onmessage = ({ data }) => {
  if (data.ready) { ready = true; clearTimeout(slow); $('version').textContent = `EpiNumerics ${data.version}. `; return calculate() }
  if (data.failed) { failed = true; console.error(data.failed); return calculate() }
  if (data.id === asked) results(data.result)
}
worker.onerror = () => { failed = true; calculate() }
slow = setTimeout(() => { waiting = 'Still downloading. On a slow connection this can take several minutes. You can enter your numbers while you wait.'; if (!failed) calculate() }, 15000)

function clearResults() {
  $('results').replaceChildren()
  $('code').hidden = true
  $('status').textContent = ''
}

function results(r) {
  clearResults()
  $('message').textContent = r.error ?? r.note
  if (r.error) return
  for (const t of r.tables) {
    const head = make('tr', {}, make('td'), ...t.columns.map(([name]) => make('th', { scope: 'col', textContent: name })))
    const rows = t.rows.map(([name, ...cells]) => make('tr', {}, make('th', { scope: 'row', textContent: name }), ...cells.map((x, i) => make('td', {}, ...cell(x, t.columns[i][1])))))
    $('results').append(make('section', {}, make('h3', { textContent: t.title }), ...(t.about ? [make('p', { textContent: t.about })] : []), make('div', { className: 'scroll' }, make('table', { className: 'out' }, make('thead', {}, head), make('tbody', {}, ...rows)))))
  }
  $('python').textContent = r.code
  $('copy').textContent = 'Copy'
  $('code').hidden = false
  $('status').textContent = 'Results updated.'
}

const boxes = () => [...$('inputs').querySelectorAll('input')]

function calculate() {
  const all = boxes(), values = all.map(read), { grid } = state
  clearResults()
  asked++
  for (const [i, e] of all.entries()) { e.setAttribute('aria-invalid', e.value.trim() !== '' && Number.isNaN(values[i])); e.removeAttribute('aria-describedby') }
  const say = (s, e) => { $('message').textContent = s; e?.setAttribute('aria-describedby', 'message') }
  const wrong = all.find((e, i) => e.value.trim() !== '' && Number.isNaN(values[i])), empty = all.find((e) => e.value.trim() === '')
  if (failed) return say('The calculators couldn’t load. Check your connection, then reload the page.')
  if (wrong) return say(`${wrong.getAttribute('aria-label')}: use ${wrong.dataset.decimal ? 'a number' : 'a whole number'}, 0 or more.`, wrong)
  if (all.every((e) => e.value.trim() === '')) return say('Enter your numbers.')
  if (empty) return say(`${empty.getAttribute('aria-label')}: still to fill in.${grid ? ' Use 0 if there were none.' : ''}`, empty)
  if (!ready) return say(waiting)
  say('Calculating…')
  const wide = grid?.[0].length
  const send = grid ? grid.map((_, r) => values.slice(r * wide, (r + 1) * wide)) : Object.fromEntries(current.fields.map((f, i) => [f.id, values[i]]))
  worker.postMessage({ id: asked, name: current.id, values: JSON.stringify(send) })
}

const button = (text, act, on = true) => make('button', { type: 'button', textContent: text, disabled: !on, onclick: act })
function edited() { state.example = false; $('example').hidden = true }

function clear() {
  if (state.grid) state.grid = state.grid.map((r) => r.map(() => ''))
  else state.fields = state.fields.map(() => '')
  Object.assign(state, { rows: [], columns: [] })
  edited()
  draw()
  calculate()
  boxes()[0].focus()
}

// Adds or removes the last row or column. What's removed comes back if it's added again
function resize(kind, more) {
  const { grid } = state, first = grid.length, wide = grid[0].length, gone = state[kind]
  if (kind === 'rows') {
    if (more) { const r = gone.pop() ?? []; grid.push(grid[0].map((_, i) => r[i] ?? '')) } else gone.push(grid.pop())
  } else if (more) { const c = gone.pop() ?? []; grid.forEach((r, i) => r.push(c[i] ?? '')) } else gone.push(grid.map((r) => r.pop()))
  edited()
  draw()
  calculate()
  const wideNow = state.grid[0].length, buttons = [...$('inputs').querySelectorAll('button')], find = (t) => buttons.find((b) => b.dataset.kind === kind + t && !b.disabled)
  if (more) boxes()[kind === 'rows' ? first * wideNow : wide].focus()
  else (find('-') ?? find('+')).focus()
}

function drawGrid() {
  const g = current.grid, { grid } = state, names = Array.isArray(g.columns) ? g.columns : grid[0].map((_, i) => `${g.column} ${i + 1}`)
  const rowName = (r) => g.rows?.[r] ?? `${g.row} ${r + 1}`
  const top = (label) => make('th', { scope: 'col', textContent: label })
  const body = grid.map((row, r) => make('tr', {}, make('th', { scope: 'row', textContent: rowName(r) }), ...row.map((v, c) => {
    const e = input(`${rowName(r)}, ${names[c]}`, v, g.decimal?.includes(c))
    e.addEventListener('input', () => { grid[r][c] = e.value; totals() })
    e.addEventListener('paste', (p) => paste(p, r, c))
    return make('td', {}, e)
  }), ...(g.totals ? [make('td', { className: 'total' })] : [])))
  if (g.totals) body.push(make('tr', {}, make('th', { scope: 'row', textContent: 'Total' }), ...names.map(() => make('td', { className: 'total' })), make('td', { className: 'total' })))
  const table = make('table', { className: 'entry' }, make('thead', {}, make('tr', {}, make('td'), ...names.map(top), ...(g.totals ? [top('Total')] : []))), make('tbody', {}, ...body))
  const change = (kind, what, count) => ['+', '-'].map((sign) => {
    const b = button(sign === '+' ? `Add a ${what}` : `Remove last ${what}`, () => resize(kind, sign === '+'), sign === '+' ? count < g.max : count > g.min)
    b.dataset.kind = kind + sign
    return b
  })
  const buttons = [...(g.rows ? [] : change('rows', g.row.toLowerCase(), grid.length)), ...(g.column ? change('columns', 'column', grid[0].length) : []), button('Clear', clear)]
  $('inputs').replaceChildren(make('div', { className: 'scroll' }, table), make('p', { className: 'buttons' }, ...buttons))
  totals()
}

// Cells copied from a spreadsheet fill the boxes across and down
function paste(event, row, column) {
  const lines = event.clipboardData.getData('text').replace(/\r?\n$/, '').split(/\r?\n/).map((l) => l.split('\t')), g = current.grid, { grid } = state
  if (lines.length === 1 && lines[0].length === 1) return
  event.preventDefault()
  if (!g.rows) while (grid.length < Math.min(row + lines.length, g.max)) grid.push(grid[0].map(() => ''))
  if (g.column) { const need = Math.min(column + Math.max(...lines.map((l) => l.length)), g.max); while (grid[0].length < need) grid.forEach((r) => r.push('')) }
  lines.forEach((l, i) => l.forEach((v, j) => { if (grid[row + i]?.[column + j] !== undefined) grid[row + i][column + j] = v.trim() }))
  edited()
  draw()
  calculate()
  boxes()[row * grid[0].length + column].focus()
}

function totals() {
  if (!current.grid.totals) return
  const v = [...$('inputs').querySelectorAll('tbody tr')].slice(0, -1).map((tr) => [...tr.querySelectorAll('input')].map(read))
  const sums = [...v.map(([a, b]) => a + b), v[0][0] + v[1][0], v[0][1] + v[1][1], v.flat().reduce((a, b) => a + b)]
  $('inputs').querySelectorAll('td.total').forEach((td, i) => { td.textContent = Number.isNaN(sums[i]) ? '' : sums[i].toLocaleString('en') })
}

function draw() {
  if (state.grid) return drawGrid()
  $('inputs').replaceChildren(make('div', { className: 'fields' }, ...current.fields.map((f, i) => {
    const e = input(f.label, state.fields[i], f.decimal)
    e.addEventListener('input', () => { state.fields[i] = e.value })
    return make('label', {}, make('span', { textContent: f.label }), make('span', { className: 'box' }, e, f.unit ?? ''))
  })), make('p', { className: 'buttons' }, button('Clear', clear)))
}

function open() {
  const here = calculators.find((c) => location.pathname.startsWith(`/${c.id}`))
  current = here ?? calculators[0]
  document.title = here ? `${here.title} | EpiNumerics` : home
  $('name').textContent = current.name
  $('help').textContent = current.help
  $('statcalc').textContent = `In StatCalc: ${current.statcalc}.`
  $('statcalc').hidden = !current.statcalc
  $('pick').value = current.id
  document.querySelectorAll('nav a').forEach((a) => (a.pathname === `/${current.id}/` ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current')))
  // What was typed is kept while moving between calculators
  state = saved[current.id] ??= { example: true, rows: [], columns: [], ...(current.grid ? { grid: structuredClone(current.grid.values) } : { fields: current.fields.map((f) => f.value) }) }
  $('example').hidden = !state.example
  draw()
  calculate()
}

// Every calculator has its own address, but moving between them keeps this page, so Python isn't loaded again
const go = (id) => { if (location.pathname !== `/${id}/`) history.pushState(null, '', `/${id}/`); clearTimeout(timer); open() }
$('pick').addEventListener('change', (e) => go(e.target.value))
$('menu').addEventListener('click', (e) => {
  const a = e.target.closest('a')
  if (!a || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return
  e.preventDefault()
  go(a.pathname.replaceAll('/', ''))
})
$('form').addEventListener('input', () => { edited(); asked++; $('message').textContent = ''; clearResults(); clearTimeout(timer); timer = setTimeout(calculate, 250) })
$('form').addEventListener('focusin', (e) => { if (e.target.matches('input')) e.target.select() })
$('form').addEventListener('submit', (e) => e.preventDefault())
$('copy').addEventListener('click', async () => {
  try { await navigator.clipboard.writeText($('python').textContent); $('copy').textContent = 'Copied' } catch { getSelection().selectAllChildren($('python')); $('copy').textContent = 'Selected. Press Ctrl+C' }
})
addEventListener('popstate', () => { clearTimeout(timer); open() })
$('loading').remove()
// Addresses used to look like /#two-by-two
if (calculators.some((c) => `#${c.id}` === location.hash)) history.replaceState(null, '', `/${location.hash.slice(1)}/`)
open()
