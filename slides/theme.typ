// Colours, sizes and small helpers shared by all slide files.

// Linea tokens. Meaning only in blue, green, red and grey;
// cream, teal, ochre and sand are decoration and never mean anything.
#let blue = rgb("#0087BD")
#let green = rgb("#009F6B")
#let red = rgb("#D9434F")
#let grey = rgb("#8E877A")
#let ink = rgb("#262626")
#let paper = white
#let cream = rgb("#EFE8D8")
#let sand = rgb("#D9CDB3")
#let primary = rgb("#36677A") // teal, decorative
#let highlight = rgb("#C99A3B") // ochre, decorative

#let mono = "IBM Plex Mono"

// Two text sizes, plus headings.
#let BIG = 24pt
#let SMALL = 17pt

// Element type -> colour.
#let tcol = (
  u8: grey,
  u32: green,
  usize: grey,
  u64: grey,
  bf16: red,
  f32: blue,
  f64: grey,
)

// 49152 -> "49 152" (thin space as thousands separator)
#let fmt(n) = {
  let s = str(n)
  let out = ""
  for (i, c) in s.clusters().enumerate() {
    if i > 0 and calc.rem(s.len() - i, 3) == 0 { out += "\u{2009}" }
    out += c
  }
  out
}

// Token piece as shown on slides: "Ġ" (leading space) -> "␣", "Ċ" (newline) -> "↵"
#let piece(s) = text(font: mono, s.replace("Ġ", "␣").replace("Ċ", "↵"))

#let to = box(inset: (x: 1.5mm), text(size: BIG)[→])

#let add = box(inset: (left: 1.6mm), baseline: 1.2mm, circle(radius: 3.4mm, stroke: 1.8pt + highlight,
  align(center + horizon, text(size: SMALL, weight: 700, fill: highlight)[+])))

#let chip(n, name) = box(stroke: 1.2pt + ink, inset: (x: 2.5mm, y: 2.5mm),
  [#text(fill: highlight, weight: 700)[#n]#h(1.5mm)#name])

#let small(body) = text(size: SMALL, body)
