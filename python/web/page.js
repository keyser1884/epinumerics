import calculators from './calculators.json' with { type: 'json' }

const $ = (id) => document.getElementById(id)
const make = (tag, props = {}, ...children) => { const e = Object.assign(document.createElement(tag), props); e.append(...children); return e }
const input = (label, value, decimal) => {
  const e = make('input', { inputMode: decimal ? 'decimal' : 'numeric', value, autocomplete: 'off' })
  e.setAttribute('aria-label', label)
  e.dataset.decimal = decimal ? 1 : ''
  return e
}
const read = (e) => { const s = e.value.trim().replace(/,(?=\d{3}(\D|$))/g, ''); return (e.dataset.decimal ? /^\d*\.?\d+$/ : /^\d+$/).test(s) ? Number(s) : NaN }

// Numbers
const power = (x) => { const [m, e] = x.toExponential(2).split('e'); return [`${m} × 10`, make('sup', { textContent: Number(e) })] }
const show = {
  n: (x) => (x !== 0 && (Math.abs(x) < 5e-5 || Math.abs(x) >= 1e7) ? power(x) : [x.toFixed(4)]),
  p: (x) => (x >= 1e-6 ? [x.toFixed(6)] : x > 0 ? power(x) : ['Below 10', make('sup', { textContent: '-300' })]),
  i: (x) => [x.toLocaleString('en')],
  pc: (x) => [`${x.toFixed(2)}%`],
}
const cell = (x, kind) => (x === null ? [] : x === 'undefined' ? ['Undefined'] : x === 'infinite' ? ['Infinite'] : show[kind](x))

let current, grid, timer, asked = 0, ready = false, failed = false
const saved = {}
const worker = new Worker('worker.js', { type: 'module' })
worker.onmessage = ({ data }) => {
  if (data.ready) { ready = true; return calculate() }
  if (data.failed) { failed = true; console.error(data.failed); return calculate() }
  if (data.id === asked) results(data.result)
}
worker.onerror = () => { failed = true; calculate() }

function results(r) {
  $('results').replaceChildren()
  $('code').hidden = !!r.error
  $('message').textContent = r.error ?? r.note
  if (r.error) return
  for (const t of r.tables) {
    const head = make('tr', {}, make('td'), ...t.columns.map(([name]) => make('th', { scope: 'col', textContent: name })))
    const rows = t.rows.map(([name, ...cells]) => make('tr', {}, make('th', { scope: 'row', textContent: name }), ...cells.map((x, i) => make('td', {}, ...cell(x, t.columns[i][1])))))
    $('results').append(make('section', {}, make('h3', { textContent: t.title }), make('table', { className: 'out' }, make('thead', {}, head), make('tbody', {}, ...rows))))
  }
  $('python').textContent = r.code
  $('copy').textContent = 'Copy'
}

function calculate() {
  const boxes = [...$('inputs').querySelectorAll('input')], values = boxes.map(read)
  boxes.forEach((e, i) => e.setAttribute('aria-invalid', e.value.trim() !== '' && Number.isNaN(values[i])))
  $('results').replaceChildren()
  $('code').hidden = true
  asked++
  const say = (s) => { $('message').textContent = s }
  if (failed) return say('The calculator couldn’t load. Check your connection, then reload the page.')
  if (boxes.some((e) => e.value.trim() === '')) return say(grid ? 'Fill in every box. Use 0 if there were none.' : 'Fill in every box.')
  if (values.some(Number.isNaN)) return say(boxes.some((e, i) => Number.isNaN(values[i]) && e.dataset.decimal) ? 'Use numbers only, 0 or more.' : 'Use whole numbers only, 0 or more.')
  if (!ready) return say('Getting the calculator ready. The first visit downloads about 25 MB.')
  say('Calculating…')
  const wide = grid?.[0].length
  const send = grid ? grid.map((_, r) => values.slice(r * wide, (r + 1) * wide)) : Object.fromEntries(current.fields.map((f, i) => [f.id, values[i]]))
  worker.postMessage({ id: asked, name: current.id, values: JSON.stringify(send) })
}

function drawGrid() {
  const g = current.grid, names = Array.isArray(g.columns) ? g.columns : grid[0].map((_, i) => `${g.column} ${i + 1}`)
  const rowName = (r) => g.rows?.[r] ?? `${g.row} ${r + 1}`
  const total = (label) => make('th', { scope: 'col', textContent: label })
  const body = grid.map((row, r) => make('tr', {}, make('th', { scope: 'row', textContent: rowName(r) }), ...row.map((v, c) => {
    const e = input(`${rowName(r)}, ${names[c]}`, v, g.decimal?.includes(c))
    e.addEventListener('input', () => { grid[r][c] = e.value; totals() })
    return make('td', {}, e)
  }), ...(g.totals ? [make('td', { className: 'total' })] : [])))
  if (g.totals) body.push(make('tr', {}, make('th', { scope: 'row', textContent: 'Total' }), ...names.map(() => make('td', { className: 'total' })), make('td', { className: 'total' })))
  const table = make('table', { className: 'entry' }, make('thead', {}, make('tr', {}, make('td'), ...names.map(total), ...(g.totals ? [total('Total')] : []))), make('tbody', {}, ...body))
  const button = (text, on, act) => make('button', { type: 'button', textContent: text, disabled: !on, onclick: () => { act(); drawGrid(); calculate() } })
  const buttons = []
  if (!g.rows) {
    const what = g.row.toLowerCase()
    buttons.push(button(`Add a ${what}`, grid.length < g.max, () => grid.push(grid[0].map(() => ''))), button(`Remove a ${what}`, grid.length > g.min, () => grid.pop()))
  }
  if (g.column) buttons.push(button('Add a column', grid[0].length < g.max, () => grid.forEach((r) => r.push(''))), button('Remove a column', grid[0].length > g.min, () => grid.forEach((r) => r.pop())))
  $('inputs').replaceChildren(make('div', { className: 'scroll' }, table), ...(buttons.length ? [make('p', { className: 'buttons' }, ...buttons)] : []))
  totals()
}

function totals() {
  if (!current.grid.totals) return
  const v = [...$('inputs').querySelectorAll('tbody tr')].slice(0, -1).map((tr) => [...tr.querySelectorAll('input')].map(read))
  const sums = [...v.map(([a, b]) => a + b), v[0][0] + v[1][0], v[0][1] + v[1][1], v.flat().reduce((a, b) => a + b)]
  $('inputs').querySelectorAll('td.total').forEach((td, i) => { td.textContent = Number.isNaN(sums[i]) ? '' : sums[i].toLocaleString('en') })
}

function open() {
  current = calculators.find((c) => `#${c.id}` === location.hash) ?? calculators[0]
  document.title = `${current.name} – EpiNumerics`
  $('name').textContent = current.name
  $('help').textContent = current.help
  $('pick').value = current.id
  document.querySelectorAll('nav a').forEach((a) => (a.hash === `#${current.id}` ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current')))
  // What was typed is kept while moving between calculators
  const mine = saved[current.id] ??= current.grid ? structuredClone(current.grid.values) : current.fields.map((f) => f.value)
  grid = current.grid ? mine : null
  if (grid) drawGrid()
  else $('inputs').replaceChildren(make('div', { className: 'fields' }, ...current.fields.map((f, i) => {
    const e = input(f.label, mine[i], f.decimal)
    e.addEventListener('input', () => { mine[i] = e.value })
    return make('label', {}, make('span', { textContent: f.label }), make('span', { className: 'box' }, e, f.unit ?? ''))
  })))
  calculate()
}

for (const group of new Set(calculators.map((c) => c.group))) {
  const mine = calculators.filter((c) => c.group === group)
  $('menu').append(make('h2', { textContent: group }), make('ul', {}, ...mine.map((c) => make('li', {}, make('a', { href: `#${c.id}`, textContent: c.name })))))
  $('pick').append(make('optgroup', { label: group }, ...mine.map((c) => make('option', { value: c.id, textContent: c.name }))))
}
$('pick').addEventListener('change', (e) => { location.hash = e.target.value })
$('form').addEventListener('input', () => { asked++; $('message').textContent = ''; $('results').replaceChildren(); $('code').hidden = true; clearTimeout(timer); timer = setTimeout(calculate, 250) })
$('form').addEventListener('submit', (e) => e.preventDefault())
$('copy').addEventListener('click', async () => {
  try { await navigator.clipboard.writeText($('python').textContent); $('copy').textContent = 'Copied' } catch { getSelection().selectAllChildren($('python')); $('copy').textContent = 'Selected. Press Ctrl+C' }
})
addEventListener('hashchange', open)
open()
