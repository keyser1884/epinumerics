// Runs the Python library off the main thread, so the page stays responsive.
import { loadPyodide } from './py/pyodide.mjs'

const file = async (name) => {
  const r = await fetch(new URL(name, import.meta.url))
  if (!r.ok) throw new Error(`${name}: ${r.status}`)
  return r
}
const ready = (async () => {
  const [py, wheel, app] = await Promise.all([loadPyodide({ packages: ['numpy', 'scipy'] }), file('epinumerics.whl').then((r) => r.arrayBuffer()), file('app.py').then((r) => r.text())])
  py.unpackArchive(wheel, 'wheel')
  py.runPython(app)
  return py.globals
})()
ready.then((g) => postMessage({ ready: true, version: g.get('VERSION') }), (e) => postMessage({ failed: String(e) }))

// If several requests arrive while one is running, only the newest is worth doing
let next = null
onmessage = async ({ data }) => {
  const waiting = next !== null
  next = data
  if (waiting) return
  const g = await ready
  setTimeout(() => {
    const { id, name, values } = next
    next = null
    try { postMessage({ id, result: JSON.parse(g.get('run')(name, values)) }) } catch (e) { postMessage({ id, result: { error: 'Something went wrong with this calculation.' } }); console.error(e) }
  })
}
