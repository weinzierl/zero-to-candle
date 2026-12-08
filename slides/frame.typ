// Page frame shared by the slides and the video frames: page setup, the
// La Linea line, the grain, `slide` and `titled`.

#import "theme.typ": *
#import "diagrams.typ": legend

#let W = 297mm // Typst's presentation-16-9 page
#let H = 167.0625mm

// The one continuous line: flat, then ten stairs, then out of the page.
// `step` puts a dot on that stair (0: none).
#let linea(color, step: 0, dot: highlight) = box(width: W, height: H, {
  let (base, x0, sw, rise) = (159mm, 47mm, 22.6mm, 1.5mm)
  let pts = ((0mm, base), (x0, base))
  for i in range(10) {
    pts.push((x0 + i * sw, base - (i + 1) * rise))
    pts.push((x0 + (i + 1) * sw, base - (i + 1) * rise))
  }
  pts.push((W, base - 10 * rise))
  let path = (curve.move(pts.first()),) + pts.slice(1).map(p => curve.line(p))
  place(top + left, curve(stroke: (paint: color, thickness: 3.5pt, join: "miter"), ..path))
  if step > 0 {
    let r = 3.2mm
    place(top + left,
      dx: x0 + (step - 1) * sw + sw / 2 - r,
      dy: base - step * rise - 2 * r - 1.75pt,
      circle(radius: r, fill: dot))
  }
})

#let setup(doc) = {
  set page(paper: "presentation-16-9", margin: (left: 22mm, right: 22mm, top: 13mm, bottom: 26mm))
  set text(font: "Jost", size: BIG, fill: ink, lang: "en")
  set par(leading: 0.6em)
  show raw: set text(font: "IBM Plex Mono", size: SMALL)
  set raw(theme: none) // no syntax colours: colour is reserved for meaning
  doc
}

#let label(body) = text(size: SMALL, weight: 500, tracking: 0.12em, upper(body))

// Decorative grain like film or rough paper: a grey noise image computed here
// in Typst (fine grain plus small paper bumps of about half a millimetre),
// laid over the page. Same pixels every build. `grain: 0%` turns it off.
#let grain = 14% // opacity of the texture
#let grain-tile(n: 480, cells: 60, seed: 20261207) = {
  let M = 2147483648
  let s = seed
  // coarse, periodic lattice for the paper texture
  let lat = ()
  for _ in range(cells * cells) {
    s = calc.rem(s * 1103515245 + 12345, M)
    lat.push(s / M)
  }
  let alpha = int(grain / 100% * 255)
  let px = ()
  for y in range(n) {
    let fy = y / n * cells
    let (iy, ty) = (calc.floor(fy), calc.fract(fy))
    for x in range(n) {
      let fx = x / n * cells
      let (ix, tx) = (calc.floor(fx), calc.fract(fx))
      let at(i, j) = lat.at(calc.rem(j, cells) * cells + calc.rem(i, cells))
      let top = at(ix, iy) * (1 - tx) + at(ix + 1, iy) * tx
      let bot = at(ix, iy + 1) * (1 - tx) + at(ix + 1, iy + 1) * tx
      let paper = top * (1 - ty) + bot * ty
      // fine grain: sum of three uniforms, roughly Gaussian
      let g = 0
      for _ in range(3) {
        s = calc.rem(s * 1103515245 + 12345, M)
        g += s / M
      }
      let v = 0.88 * (g / 3 - 0.5) * 3.4 + 0.12 * (paper - 0.5) * 2.6 + 0.62
      px.push(calc.clamp(int(v * 255), 0, 255))
      px.push(alpha)
    }
  }
  image(bytes(px), format: (encoding: "lumaa8", width: n, height: n), width: 36mm, scaling: "pixelated")
}
#let grain-fill = tiling(size: (36mm, 36mm), grain-tile())

#let slide(bg: cream, fg: ink, step: 0, body) = {
  set page(fill: bg, background: {
    if grain > 0% { place(top + left, block(width: W, height: H, clip: true, rect(width: W, height: H, fill: grain-fill, stroke: none))) }
    linea(fg, step: step)
  })
  set text(fill: fg)
  body
  pagebreak(weak: true)
}

// -------------------------------------------------- plain slide frame --

#let titled(lbl, title, body, step: 0) = slide(step: step)[
  #grid(columns: (1fr, auto), align: top, label(lbl), legend())
  #text(size: 34pt, weight: 500, title)
  #v(5mm)
  #body
]

