import { useEffect, useRef, useState } from 'react'

const LINES = 18
const STEP = 20
/** As strong as at the right edge. The style sheet fades them out to the left: a gradient in the canvas costs several times as much. */
const COLOURS = { up: 'rgba(36, 81, 214, .5)', down: 'rgba(217, 72, 15, .5)' }
/** Two frames of a 60 Hz screen, so at most 30 drawings a second. */
const PAUSE_MS = 33.32

const ease = (value: number) => {
  const x = Math.max(0, Math.min(1, value))
  return x * x * (3 - 2 * x)
}

/** All lines start together. From `split` on (a share of the width) the blue ones rise and the orange ones fall. */
function draw(context: CanvasRenderingContext2D, width: number, height: number, split: number, time: number) {
  // On a narrow screen the canvas is only the free strip below the text (see shell.css), so every size follows its height.
  const look = width <= 860
    ? { middle: 0.55 * height, gap: 0.007 * height, up: [0.05, 0.3], down: [0.02, 0.2], wave: [0.05 * height, 0.03 * height] }
    : { middle: 0.9 * height, gap: 1.8, up: [0.12, 0.95], down: [0.02, 0.2], wave: [4, 20] }
  context.clearRect(0, 0, width, height)
  context.lineWidth = 1
  for (const way of ['up', 'down'] as const) {
    context.strokeStyle = COLOURS[way]
    const sign = way === 'up' ? -1 : 1
    // One path for all lines of a colour. A stroke for each line takes about three times as long on a large screen.
    context.beginPath()
    for (let line = 0; line < LINES; line++) {
      const part = line / (LINES - 1)
      const reach = height * (look[way][0] + look[way][1] * part)
      const phase = time * 0.00022 + part * 1.7 + (way === 'down' ? 1.1 : 0)
      for (let x = -STEP; x <= width + STEP; x += STEP) {
        const open = ease((x / width - split) / 0.85)
        const y = look.middle + sign * (line * look.gap + open * reach) +
          Math.sin(x * 0.0042 + phase) * (look.wave[0] + look.wave[1] * open)
        if (x < 0) context.moveTo(x, y)
        else context.lineTo(x, y)
      }
    }
    context.stroke()
  }
}

/** Thin lines that run together and split into blue and orange. Decoration only: a page is complete without it. */
export function Background({ moving = false }: { moving?: boolean }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const time = useRef(9000)
  const [paused, setPaused] = useState(false)
  // Without lines there is nothing to pause.
  const [drawn, setDrawn] = useState(false)

  useEffect(() => {
    const element = canvas.current
    if (!element || !('ResizeObserver' in window) || !('IntersectionObserver' in window)) return
    let context: CanvasRenderingContext2D | null = null
    try { context = element.getContext('2d') } catch { /* No canvas, no lines. */ }
    const calm = window.matchMedia('(prefers-reduced-motion: reduce)')
    let frame = 0
    let last = 0
    let seen = false

    const paint = () => {
      const { clientWidth: width, clientHeight: height } = element
      if (!context || !width || !height) return
      const ratio = Math.min(window.devicePixelRatio || 1, 2)
      const [wide, high] = [Math.round(width * ratio), Math.round(height * ratio)]
      if (element.width !== wide || element.height !== high) Object.assign(element, { width: wide, height: high })
      try {
        context.setTransform(ratio, 0, 0, ratio, 0, 0)
        draw(context, width, height, moving ? 0.2 : 0.42, time.current)
        setDrawn(true)
      } catch {
        context = null
        setDrawn(false)
      }
    }
    const move = (now: number) => {
      if (!context) return
      frame = requestAnimationFrame(move)
      if (now - last < PAUSE_MS) return
      time.current += Math.min(now - last, 100)
      last = now
      paint()
    }
    // While the lines stand, no frame is requested at all.
    const update = () => {
      cancelAnimationFrame(frame)
      if (!context || !moving || paused || !seen || document.hidden || calm.matches) return
      last = performance.now()
      frame = requestAnimationFrame(move)
    }

    const size = new ResizeObserver(paint)
    const view = new IntersectionObserver((entries) => { seen = entries[entries.length - 1].isIntersecting; update() })
    size.observe(element)
    view.observe(element)
    document.addEventListener('visibilitychange', update)
    calm.addEventListener('change', update)
    return () => {
      cancelAnimationFrame(frame)
      size.disconnect()
      view.disconnect()
      document.removeEventListener('visibilitychange', update)
      calm.removeEventListener('change', update)
    }
  }, [moving, paused])

  return <>
    <canvas ref={canvas} className="background" aria-hidden="true" />
    {moving && drawn && <button type="button" className="background-button" onClick={() => setPaused(!paused)}
      aria-label={paused ? 'Play background motion' : 'Pause background motion'}>
      <svg width="14" height="16" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
        <path d={paused ? 'M4 2l10 6-10 6z' : 'M3 2h4v12H3zM9 2h4v12H9z'} /></svg>
    </button>}
  </>
}
