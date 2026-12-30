// Runs the Python library off the main thread, so the page stays responsive.
import { loadPyodide } from 'https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs'

const file = async (name) => {
  const r = await fetch(new URL(name, import.meta.url))
  if (!r.ok) throw new Error(`${name}: ${r.status}`)
  return r
}
const ready = (async () => {
  const [py, wheel, app] = await Promise.all([loadPyodide({ packages: ['numpy', 'scipy'] }), file('epinumerics.whl').then((r) => r.arrayBuffer()), file('app.py').then((r) => r.text())])
  py.unpackArchive(wheel, 'wheel')
  py.runPython(app)
  return py.globals.get('run')
})()
ready.then(() => postMessage({ ready: true }), (e) => postMessage({ failed: String(e) }))
onmessage = async ({ data: { id, name, values } }) => {
  const run = await ready
  try { postMessage({ id, result: JSON.parse(run(name, values)) }) } catch (e) { postMessage({ id, result: { error: 'Something went wrong with this calculation.' } }); console.error(e) }
}
