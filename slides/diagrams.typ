// All diagrams. One picture language for the whole deck:
//   one box = 64 numbers along a feature axis (576 = 9 boxes, 1 536 = 24 boxes),
//   one box = 1 token along the token axis, 1 byte along a byte axis,
//   a dot = 1 number, heads are separate slices, colour = element type.
// Real numbers come from data.json, written by `cargo run --example slide_data`.

#import "theme.typ": *

#let data = json("data.json")
#let cfg = data.config
#let seq = data.ids.len()
#let H = cfg.hidden_size
#let I = cfg.intermediate_size
#let V = cfg.vocab_size
#let NH = cfg.num_attention_heads
#let KV = cfg.num_key_value_heads
#let HD = calc.quo(H, NH)
#let NL = cfg.num_hidden_layers
#let bx(n) = calc.quo(n + 63, 64) // numbers -> boxes

// ------------------------------------------------------------ helpers --

#let mm(x) = x * 1mm

#let shp(..dims) = "[" + dims.pos().map(d => if type(d) == str { d } else { fmt(int(d)) }).join(", ") + "]"

// Label under a picture: name and type on the first line, shape on the second.
#let tag(name, shape, dtype) = box(stack(spacing: 1.2mm,
  text(font: mono, size: SMALL)[#if name != none [#name ]#if dtype != none [#text(fill: tcol.at(dtype, default: ink), weight: 600, dtype)]],
  if shape != none { text(font: mono, size: SMALL, shape) }))

#let glyph(rows, cols, dtype, b: 2.6mm, gap: 0.45mm, fill: auto) = {
  let c = if fill == auto { tcol.at(dtype) } else { fill }
  box(width: cols * (b + gap) - gap, height: rows * (b + gap) - gap,
    fill: tiling(size: (b + gap, b + gap), relative: "self", rect(width: b, height: b, fill: c, stroke: none)))
}

#let slices(n, rows, cols, dtype, b: 2.6mm, sp: 1.4mm) = box(stack(dir: ltr, spacing: sp,
  ..range(n).map(_ => glyph(rows, cols, dtype, b: b))))

#let dots(n, dtype, b: 2.6mm, gap: 0.45mm) = box(stack(spacing: gap,
  ..range(n).map(_ => box(width: b, height: b, align(center + horizon, circle(radius: b * 0.32, fill: tcol.at(dtype)))))))

#let folded(rows, cols, strips, dtype, b: 0.55mm, gap: 0.15mm, sp: 1.2mm, marks: ()) = {
  let per = calc.quo(rows + strips - 1, strips)
  box(stack(dir: ltr, spacing: sp, ..range(strips).map(k => box({
    glyph(per, cols, dtype, b: b, gap: gap)
    for r in marks {
      if calc.quo(r, per) == k {
        place(top + left, dy: calc.rem(r, per) * (b + gap) - 0.25mm,
          rect(width: cols * (b + gap) - gap, height: b + 0.5mm, fill: grey, stroke: none))
      }
    }
  }))))
}

#let lab(g, t) = box(stack(spacing: 2mm, g, t))
#let op(s) = box(inset: (x: 0.5mm), text(size: BIG, s))
#let flow(..items) = grid(columns: items.pos().len(), column-gutter: 1.5mm, align: bottom, ..items.pos())

#let vheat(v, lo, hi, dtype) = if v == none { grey } else {
  let t = calc.min(calc.max((v - lo) / (hi - lo), 0), 1)
  color.mix((tcol.at(dtype), t * 100%), (paper, (1 - t) * 100%))
}

#let cells(rows, lo, hi, dtype, size: 4mm, gap: 0.4mm) = grid(
  columns: rows.at(0).len() * (size,), rows: size, gutter: gap,
  ..rows.flatten().map(v => rect(width: size, height: size, fill: vheat(v, lo, hi, dtype), stroke: none)),
)

#let bars(vals, dtype, w: 170mm, h: 11mm, m: auto) = {
  let m = if m == auto { calc.max(..vals.map(calc.abs)) } else { m }
  let bw = w / vals.len()
  box(width: w, height: h, {
    place(top + left, dy: h / 2, line(length: w, stroke: 0.6pt + ink))
    for (i, v) in vals.enumerate() {
      let bh = calc.abs(v) / m * h / 2
      place(top + left, dx: i * bw, dy: if v >= 0 { h / 2 - bh } else { h / 2 },
        rect(width: bw * 0.72, height: bh, fill: tcol.at(dtype)))
    }
  })
}

#let poly(pts, paint: ink, th: 1.2pt) = place(top + left, curve(
  stroke: (paint: paint, thickness: th, join: "miter"),
  curve.move((mm(pts.first().at(0)), mm(pts.first().at(1)))),
  ..pts.slice(1).map(p => curve.line((mm(p.at(0)), mm(p.at(1))))),
))

#let arrow(a, b, paint: ink, th: 1.4pt, head: 2.6) = {
  let (dx, dy) = (b.at(0) - a.at(0), b.at(1) - a.at(1))
  let l = calc.sqrt(dx * dx + dy * dy)
  let (ux, uy) = (dx / l, dy / l)
  let base = (b.at(0) - ux * head, b.at(1) - uy * head)
  poly((a, base), paint: paint, th: th)
  let w = head * 0.45
  place(top + left, curve(fill: paint, stroke: none,
    curve.move((mm(b.at(0)), mm(b.at(1)))),
    curve.line((mm(base.at(0) - uy * w), mm(base.at(1) + ux * w))),
    curve.line((mm(base.at(0) + uy * w), mm(base.at(1) - ux * w))),
    curve.close()))
}

#let at(x, y, body) = place(top + left, dx: mm(x), dy: mm(y), body)

#let legend() = box(text(size: SMALL, stack(dir: ltr, spacing: 3mm,
  box(stack(dir: ltr, spacing: 1.2mm, box(width: 3mm, height: 3mm, stroke: 0.8pt + ink), [64 numbers])),
  ..(("f32", blue), ("bf16", red), ("u32", green), ("other", grey)).map(((t, c)) =>
    box(stack(dir: ltr, spacing: 1.2mm, box(width: 3mm, height: 3mm, fill: c), text(font: mono, t)))))))

#let hexs(n) = { let s = str(n, base: 16); if s.len() < 2 { "0" + s } else { s } }
#let byteboxes(bs, b: 7mm) = stack(dir: ltr, spacing: 0.8mm, ..bs.map(c => box(stack(spacing: 1mm,
  box(width: b, height: b, fill: tcol.u8, align(center + horizon, text(size: SMALL, fill: white,
    if c == 32 { "␣" } else if c < 128 { str.from-unicode(c) } else { "" }))),
  align(center, text(font: mono, size: SMALL * 0.75, hexs(c)))))))

#let heatmap(rows, toks, lo, hi, size: 3.7mm) = {
  let l(t) = text(size: SMALL * 0.7, piece(t))
  grid(columns: (20mm, auto), column-gutter: 1.5mm, row-gutter: 1.5mm,
    [], grid(columns: toks.len() * (size,), gutter: 0.4mm,
      ..toks.map(t => box(width: size, height: 13mm, align(bottom + center, rotate(-90deg, reflow: true, l(t)))))),
    grid(rows: toks.len() * (size,), gutter: 0.4mm, ..toks.map(t => align(right + horizon, l(t)))),
    cells(rows, lo, hi, "f32", size: size),
  )
}

#let mask(n, b: 2.6mm, gap: 0.45mm) = grid(columns: n * (b,), rows: b, gutter: gap,
  ..range(n * n).map(k => {
    let future = calc.rem(k, n) > calc.quo(k, n)
    rect(width: b, height: b, fill: if future { grey } else { white }, stroke: if future { none } else { 0.6pt + blue })
  }))

#let bitstrip(bits, parts, dtype, faded: 0) = {
  let c = tcol.at(dtype)
  let bit(i, b) = if i >= bits.len() - faded {
    box(width: 5mm, height: 7mm, stroke: 0.8pt + c, align(center + horizon, text(font: mono, size: SMALL, fill: c, b)))
  } else {
    box(width: 5mm, height: 7mm, fill: c, align(center + horizon, text(font: mono, size: SMALL, fill: white, b)))
  }
  let chars = bits.clusters()
  let start = 0
  let groups = ()
  for n in parts { groups.push(range(start, start + n)); start += n }
  stack(dir: ltr, spacing: 2mm, ..groups.map(g => box(stack(dir: ltr, spacing: 0.4mm, ..g.map(i => bit(i, chars.at(i)))))))
}

// ------------------------------------------------- reading the pictures --

#let reading-boxes = {
  let b = 3mm
  [One box holds 64 numbers. Along the token axis, one box is one token.]
  v(8mm)
  grid(columns: 4, column-gutter: 14mm, row-gutter: 8mm, align: bottom,
    lab(glyph(1, 9, "f32", b: b), tag("vector", shp(H), "f32")),
    lab(glyph(seq, 9, "f32", b: b), tag("matrix", shp(seq, H), "f32")),
    lab(glyph(9, 9, "bf16", b: b), tag("matrix", shp(H, H), "bf16")),
    lab(slices(NH, seq, 1, "f32", b: b), tag("tensor", shp(NH, seq, HD), "f32")),
  )
}

#let reading-colours = {
  grid(columns: (10mm, 70mm, 1fr), row-gutter: 5mm, align: horizon,
    box(width: 7mm, height: 7mm, fill: blue), text(font: mono, weight: 600, fill: blue)[f32], [every number we compute with],
    box(width: 7mm, height: 7mm, fill: red), text(font: mono, weight: 600, fill: red)[bf16], [a weight as stored in the file],
    box(width: 7mm, height: 7mm, fill: green), text(font: mono, weight: 600, fill: green)[u32], [a token id, 0 to 49 151],
    box(width: 7mm, height: 7mm, fill: grey), text(font: mono, weight: 600, fill: grey)[u8 usize u64 f64], [bytes, lengths, counters, config values],
  )
}

// ------------------------------------------------------------ data types --

#let text-bytes = {
  let bs = array(bytes(data.prompt))
  [A string is a row of bytes, as long as it needs to be. Here 16 bytes, one per character.]
  v(8mm)
  byteboxes(bs, b: 10mm)
  v(6mm)
  tag("text: &str", "text.len() = " + str(bs.len()), "u8")
}

#let text-chars = {
  [A Rust `char` is a Unicode code point. UTF-8 stores it in 1 to 4 bytes.]
  v(6mm)
  grid(columns: 3, column-gutter: 12mm, row-gutter: 3mm, align: horizon,
    [e], raw("U+0065"), byteboxes((101,), b: 8mm),
    [ü], raw("U+00FC"), byteboxes((195, 188), b: 8mm),
    [€], raw("U+20AC"), byteboxes((226, 130, 172), b: 8mm),
  )

}

#let num-f32 = {
  let b = data.bits.f32
  [32 bits: sign, exponent, fraction. This is the first weight of "Once": #data.bits.value]
  v(8mm)
  bitstrip(b, (1, 8, 23), "f32", faded: 16)
  v(6mm)
  [The last 16 bits are zero. Why?]
}

#let num-bf16 = {
  let b = data.bits.f32
  [The file stores only the top 16 bits: bf16. Same range, fewer digits.]
  v(8mm)
  bitstrip(b.slice(0, 16), (1, 8, 7), "bf16")
  v(6mm)
  [Loading appends 16 zero bits. That is the f32, exactly.]
}

#let num-ints = grid(columns: (30mm, 1fr), row-gutter: 3.5mm,
  ..(("u8", [one byte of text, 0 to 255]),
     ("u32", [token id, 0 to 49#sym.space.thin\151]),
     ("usize", [lengths and loop counters: `seq`, `layer`, `step`]),
     ("u64", [header length in the file]),
     ("f64", [config values: `rms_norm_eps`, `rope_theta`]))
    .map(((t, d)) => (text(font: mono, weight: 600, fill: tcol.at(t), t), d)).flatten())

#let num-tensor = {
  [A tensor is one flat buffer, row by row. Element \[i, j\] of a \[2, 3\] tensor sits at i × 3 + j.]
  v(10mm)
  let c(n) = box(width: 12mm, height: 12mm, fill: tcol.f32, align(center + horizon, text(font: mono, fill: white, str(n))))
  stack(dir: ltr, spacing: 30mm,
    grid(columns: 3, gutter: 1mm, ..range(6).map(c)),
    align(horizon, stack(dir: ltr, spacing: 1mm, ..range(6).map(c))))
}

// ------------------------------------------------------------ files --

#let kv3(rows) = grid(columns: 3, column-gutter: 10mm, row-gutter: 3.2mm,
  ..rows.map(((k, v, t)) => (
    text(font: mono, size: SMALL, k),
    text(font: mono, size: SMALL, v),
    text(font: mono, size: SMALL, fill: tcol.at(t, default: ink), weight: 600, t))).flatten())

#let files-config = grid(columns: 2, column-gutter: 14mm,
  kv3((
    ("hidden_size", fmt(H), "usize"),
    ("num_hidden_layers", str(NL), "usize"),
    ("num_attention_heads", str(NH), "usize"),
    ("num_key_value_heads", str(KV), "usize"),
  )),
  kv3((
    ("intermediate_size", fmt(I), "usize"),
    ("vocab_size", fmt(V), "usize"),
    ("rope_theta", fmt(int(cfg.rope_theta)), "f64"),
    ("rms_norm_eps", str(cfg.rms_norm_eps), "f64"),
  )),
)

#let files-tokenizer = {
  kv3((
    ("model.vocab", fmt(data.tokenizer.vocab), "string → u32"),
    ("model.merges", fmt(data.tokenizer.merges), "string pairs"),
    ("added_tokens", str(data.tokenizer.special), "objects"),
  ))
  v(10mm)
  [vocab: every piece and its id.\ merges: which two pieces glue together, in order.]
}

#let files-safetensors = {
  let f = data.file
  let params = (f.bytes - f.header_bytes - 8) / 2
  let seg(w, fill, body) = box(width: w, height: 38mm, fill: fill, inset: 4mm, text(fill: white, body))
  stack(dir: ltr, spacing: 2mm,
    seg(50mm, tcol.u64)[8 bytes:\ header length],
    seg(70mm, tcol.u8)[#fmt(f.header_bytes) bytes:\ JSON, names and shapes],
    seg(129mm, tcol.bf16)[#fmt(params) numbers, 2 bytes each],
  )
  v(8mm)
  [Three parts, one after the other. Not to scale.]
}

#let inside-block = {
  let b = 1.3mm
  let mat(r, c, name) = lab(glyph(r, c, "bf16", b: b, gap: 0.3mm), text(font: mono, size: SMALL, name))
  let block = stack(dir: ltr, spacing: 4mm, ..(
      mat(1, 9, "norm"), mat(9, 9, "q"), mat(3, 9, "k"), mat(3, 9, "v"),
      mat(9, 9, "o"), mat(1, 9, "norm"), mat(24, 9, "gate"), mat(24, 9, "up"),
      mat(9, 24, "down"),
    ).map(m => align(bottom, m)))
  stack(spacing: 4mm,
    context {
      let front = rect(stroke: 1.5pt + red, fill: cream, inset: 4mm, block)
      let sz = measure(front)
      box(width: sz.width + 10mm, height: sz.height + 10mm, {
        for k in range(5, 0, step: -1) {
          place(top + left, dx: k * 2mm, dy: 10mm - k * 2mm,
            rect(width: sz.width, height: sz.height, stroke: 0.8pt + sand, fill: cream))
        }
        place(top + left, dy: 10mm, front)
      })
    },
    [9 tensors per block, #NL blocks: same shapes, different numbers.])
}

#let inside-table = {
  let n = NL
  let attn = 2 * H * H + 2 * KV * HD * H
  let mlp = 3 * H * I
  let emb = V * H
  let norms = (2 * n + 1) * H
  let total = emb + n * (attn + mlp) + norms
  grid(columns: (auto, 1fr), column-gutter: 14mm, align: bottom,
    lab(folded(bx(V), 9, 12, "bf16", b: 0.55mm, gap: 0.15mm, sp: 1.2mm),
      tag("embed_tokens", shp(V, H) + ", folded", "bf16")),
    [
      One row of 576 numbers per token id: a lookup table.
      #v(8mm)
      #fmt(total) numbers in the file:
      #v(3mm)
      #let parts = ((emb, [table]), (n * attn, [attention]), (n * mlp, [feed-forward]))
      #stack(dir: ltr, spacing: 0.8mm, ..parts.map(((x, name)) => box(width: 150mm * x / total, stack(spacing: 2mm,
        rect(width: 100%, height: 8mm, fill: red, stroke: none),
        text(size: SMALL)[#name\ #calc.round(x / 1e6, digits: 1) M]))))
    ],
  )
}

// ------------------------------------------------------------ lessons --
// Each lesson: (diagram next to the idea, optional second slide).

#let l1 = {
  let bs = array(bytes(data.prompt))
  let lens = data.tokens.map(t => array(bytes(t.replace("Ġ", " "))).len())
  let starts = range(lens.len()).map(k => lens.slice(0, k).sum(default: 0))
  let groups = lens.enumerate().map(((k, n)) => byteboxes(bs.slice(starts.at(k), starts.at(k) + n), b: 7.5mm))
  tag("pieces", str(seq) + " strings, variable length", "u8")
  v(3mm)
  grid(columns: seq, column-gutter: 5mm, row-gutter: 2mm, align: center,
    ..groups,
    ..range(seq).map(_ => text(size: BIG)[↓]),
    ..data.ids.map(i => box(fill: tcol.u32, inset: 2.5mm, text(fill: white, weight: 700, str(i)))))
  v(3mm)
  tag("ids", shp(seq) + ", each 0 to " + fmt(V - 1), "u32")
}

#let l2a = flow(
  lab(stack(dir: ltr, spacing: 2mm,
      box(stack(spacing: 0.45mm, ..data.ids.map(i => box(height: 2.6mm, align(horizon, text(font: mono, size: SMALL * 0.6, str(i))))))),
      glyph(seq, 1, "u32")),
    tag("ids", shp(seq), "u32")),
  op[→],
  lab(folded(bx(V), 9, 12, "f32", marks: data.ids.map(i => calc.quo(i, 64))),
    tag("m.embed", shp(V, H), "f32")),
  op[→],
  lab(glyph(seq, 9, "f32"), tag("x", shp(seq, H), "f32")),
)

#let l2b = {
  [The 4 rows of x, first 24 of 576 numbers each. White low, blue high.]
  v(8mm)
  grid(columns: (24mm, auto), column-gutter: 3mm, row-gutter: 0mm, align: horizon,
    ..data.tokens.zip(data.embed).map(((t, r)) => (align(right, piece(t)), cells((r,), -0.2, 0.2, "f32", size: 7mm, gap: 0.6mm))).flatten())
}

#let l3a = flow(
  lab(glyph(seq, 9, "f32"), tag("x", shp(seq, H), "f32")), op[÷],
  lab(dots(seq, "f32"), tag("rms", shp(seq, 1), "f32")), op[⊙],
  lab(glyph(1, 9, "f32"), tag("weight", shp(H), "f32")), op[=],
  lab(glyph(seq, 9, "f32"), tag("y", shp(seq, H), "f32")),
)

#let l3b = {
  let n = data.norm
  let t = n.token
  [Row #t, "#data.tokens.at(t).replace("Ġ", "␣")", first 48 of 576 numbers:]
  v(4mm)
  grid(columns: (70mm, auto), row-gutter: 4mm, align: horizon,
    tag("x[" + str(t) + "]", "rms " + str(calc.round(n.rms, digits: 3)), "f32"), bars(n.before, "f32"),
    tag("x[" + str(t) + "] / rms", "rms 1", "f32"), bars(n.before.map(v => v / n.rms), "f32"),
    tag("y[" + str(t) + "]", "⊙ weight", "f32"), bars(n.after, "f32"),
  )
}

#let l4row(name, heads, wname) = flow(
  lab(glyph(seq, 9, "f32"), tag("x", shp(seq, H), "f32")), op[·],
  lab(glyph(9, heads, "f32"), tag(wname, shp(H, heads * HD), "f32")), op[=],
  lab(glyph(seq, heads, "f32"), tag(name, shp(seq, heads * HD), "f32")), op[→],
  lab(slices(heads, seq, 1, "f32"), tag(name, shp(heads, seq, HD), "f32")),
)
#let l4a = l4row("q", NH, "W_qᵀ")
#let l4b = {
  l4row("k", KV, "W_kᵀ")
  v(8mm)
  [v the same. 9 query heads share 3 key/value heads.]
}

#let l5a = {
  let half(filled) = box(stack(spacing: 0.45mm, ..range(seq).map(_ => box(width: 1.3mm, height: 2.6mm,
    fill: if filled { blue } else { white }, stroke: if filled { none } else { 0.6pt + blue }))))
  flow(
    lab(slices(NH, seq, 1, "f32"), tag("q", shp(NH, seq, HD), "f32")), op[→],
    lab(stack(dir: ltr, spacing: 0.45mm, half(true), half(false)), tag("x1 | x2", shp(seq, 32) + " each", "f32")), op[with],
    lab(stack(dir: ltr, spacing: 3mm, half(true), half(true)), tag("cos, sin", shp(seq, 32) + " each", "f32")), op[→],
    lab(slices(NH, seq, 1, "f32"), tag("q", shp(NH, seq, HD), "f32")),
  )
  v(6mm)
  [The same for k.]
}

#let l5b = {
  let theta(i) = calc.pow(cfg.rope_theta, -2 * i / HD)
  let dial(i) = box(width: 64mm, height: 50mm, {
    let (cx, cy, r) = (30, 22, 17)
    at(cx - r, cy - r, circle(radius: mm(r), stroke: 0.8pt + ink))
    poly(((cx - r - 3, cy), (cx + r + 3, cy)), th: 0.5pt)
    poly(((cx, cy - r - 3), (cx, cy + r + 3)), th: 0.5pt)
    for p in range(5) {
      let a = p * theta(i)
      arrow((cx, cy), (cx + r * calc.cos(a), cy - r * calc.sin(a)), paint: blue, th: 1.6pt, head: 3)
      at(cx + (r + 4.5) * calc.cos(a) - 1.5, cy - (r + 4.5) * calc.sin(a) - 2.5, text(size: SMALL)[#p])
    }
    at(2, 43, text(size: SMALL)[pair #i: #calc.round(theta(i), digits: 2) rad / step])
  })
  [One pair (x1, x2), positions 0 to 4:]
  v(2mm)
  stack(dir: ltr, spacing: 14mm, dial(0), dial(4))
}

#let l6a = {
  let b = 2.2mm
  flow(
    lab(slices(NH, seq, 1, "f32", b: b), tag("q", shp(NH, seq, HD), "f32")), op[·],
    lab(slices(NH, 1, seq, "f32", b: b), tag("kᵀ", shp(NH, HD, seq), "f32")))
  v(6mm)
  flow(op[=],
    lab(slices(NH, seq, seq, "f32", b: b), tag("scores", shp(NH, seq, seq), "f32")), op[+],
    lab(mask(seq, b: b), tag("mask", shp(seq, seq), "f32")))
}

#let l6b = {
  let a = data.attention
  grid(columns: (auto, 1fr), column-gutter: 12mm,
    heatmap(a.scores, a.tokens, -8, 4),
    [
      #v(6mm)
      Real scores, layer #a.layer, head #a.head, for "#a.prompt"
      #v(6mm)
      Row: the token that asks.\ Column: the token that answers.
      #v(6mm)
      #box(width: 4mm, height: 4mm, fill: grey) masked: −∞
    ],
  )
}

#let l7a = {
  let b = 1.9mm
  flow(
    lab(slices(NH, seq, seq, "f32", b: b), tag("weights", shp(NH, seq, seq), "f32")), op[·],
    lab(slices(NH, seq, 1, "f32", b: b), tag("v", shp(NH, seq, HD), "f32")), op[=],
    lab(slices(NH, seq, 1, "f32", b: b), tag("out", shp(NH, seq, HD), "f32")))
}

#let l7m = {
  [Merge the 9 heads again, then one more matrix:]
  v(8mm)
  flow(
    lab(glyph(seq, 9, "f32"), tag("out", shp(seq, H), "f32")), op[·],
    lab(glyph(9, 9, "f32"), tag("W_oᵀ", shp(H, H), "f32")), op[=],
    lab(glyph(seq, 9, "f32"), tag("attn", shp(seq, H), "f32")))
}

#let l7b = {
  let a = data.attention
  grid(columns: (auto, 1fr), column-gutter: 12mm,
    heatmap(a.probs, a.tokens, 0, 1),
    [
      #v(6mm)
      The same head after softmax.
      #v(6mm)
      Every row sums to 1. This head looks at the token before.
    ],
  )
}

#let l8g(r, c) = glyph(r, c, "f32", b: 1.5mm, gap: 0.3mm)
#let l8a = stack(spacing: 5mm,
  flow(lab(l8g(seq, 9), tag("x", shp(seq, H), "f32")), op[·], lab(l8g(9, 24), tag("W_gateᵀ", shp(H, I), "f32")), op[=], lab(l8g(seq, 24), tag("gate", shp(seq, I), "f32"))),
  flow(lab(l8g(seq, 9), tag("x", shp(seq, H), "f32")), op[·], lab(l8g(9, 24), tag("W_upᵀ", shp(H, I), "f32")), op[=], lab(l8g(seq, 24), tag("up", shp(seq, I), "f32"))),
)
#let l8b = {
  let silu = box(width: 70mm, height: 48mm, {
    let pts = range(41).map(k => { let x = -5 + k * 0.2; (x, x / (1 + calc.exp(-x))) })
    let X(x) = (x + 5) * 8
    let Y(y) = 32 - y * 8
    poly(((0, Y(0)), (66, Y(0))), th: 0.6pt)
    poly(((X(0), 8), (X(0), 47)), th: 0.6pt)
    poly(pts.map(p => (X(p.at(0)), Y(p.at(1)))), paint: blue, th: 2.4pt)
    at(0, 0, text(size: SMALL)[silu(g) = g / (1 + e#super[−g])])
  })
  grid(columns: (auto, auto), column-gutter: 14mm, align: bottom,
    flow(lab(l8g(seq, 24), tag("silu(gate)", shp(seq, I), "f32")), op[⊙], lab(l8g(seq, 24), tag("up", shp(seq, I), "f32"))),
    silu)
}

#let l8c = flow(
  lab(l8g(seq, 24), tag("h", shp(seq, I), "f32")), op[·],
  lab(l8g(24, 9), tag("W_downᵀ", shp(I, H), "f32")), op[=],
  lab(l8g(seq, 9), tag("out", shp(seq, H), "f32")))

#let l9 = box(width: 250mm, height: 66mm, {
  let (cy0, ch, cg) = (4, 1.45, 0.4)
  for l in range(NL) {
    let y = cy0 + (NL - 1 - l) * (ch + cg)
    at(10, y, rect(width: 18mm, height: mm(ch), fill: if l == 16 { blue } else { sand }, stroke: none))
  }
  at(0, cy0 + (NL - 1) * (ch + cg) - 1.5, text(size: SMALL)[0])
  at(0, cy0 - 1.5, text(size: SMALL)[29])
  at(0, 62, text(font: mono, size: SMALL)[layer #text(fill: grey, weight: 600)[usize]])
  let hy = cy0 + (NL - 1 - 16) * (ch + cg)
  poly(((28, hy + 0.7), (44, 2), (44, 62), (28, hy + 0.7)), th: 0.5pt)
  let sx = 56
  arrow((sx, 62), (sx, 8), th: 3.5pt, head: 5)
  at(sx + 4, 57, text(font: mono, size: SMALL)[x from layer 15])
  at(sx + 4, 0, text(font: mono, size: SMALL)[x to layer 17])
  let branch(y0, y1, name, n) = {
    poly(((sx, y0), (sx + 12, y0)), th: 1.2pt)
    at(sx + 13, y0 - 6, chip(3)[Norm])
    at(sx + 44, y0 - 4, to)
    at(sx + 54, y0 - 6, chip(n)[#name])
    poly(((sx + 118, y0), (sx + 126, y0), (sx + 126, y1), (sx + 4, y1)), th: 1.2pt)
    at(sx - 5, y1 - 4.4, add)
  }
  branch(44, 30, "Attention", "4 to 7")
  branch(22, 12, "Feed-forward", 8)
  at(sx + 136, 4, text(size: 32pt, weight: 700, fill: highlight)[× #NL])
  at(sx + 136, 22, box(width: 52mm)[Layer 16 of #NL. Every layer has the same shapes, different numbers.])
})

#let l10a = flow(
  lab(glyph(1, 9, "f32"), tag("last", shp(H), "f32")), op[·],
  lab(folded(bx(V), 9, 12, "f32", b: 0.5mm, gap: 0.14mm, sp: 1mm), tag("m.embedᵀ", shp(H, V), "f32")), op[=],
  lab(glyph(24, 32, "f32", b: 1.1mm, gap: 0.25mm), tag("logits", shp(V), "f32")), op[→],
  lab(glyph(1, 1, "u32", b: 6mm), tag("next", none, "u32")),
)

#let l10b = {
  let top = data.top.slice(0, 4)
  [After "#data.prompt", the 4 best of #fmt(V):]
  v(4mm)
  grid(columns: (26mm, 22mm, auto, auto), column-gutter: 4mm, row-gutter: 2.5mm, align: horizon,
    ..top.map(e => (
      align(right, piece(e.at(0))),
      text(font: mono, fill: tcol.u32, str(e.at(2))),
      rect(width: calc.max(e.at(1) * 140mm, 0.6mm), height: 6mm, fill: blue, stroke: none),
      [#calc.round(e.at(1) * 100, digits: 1) %],
    )).flatten())
  v(4mm)
  [next = argmax = #text(font: mono, fill: green)[#data.next_id] #text(font: mono, fill: green, weight: 600)[u32] ("#data.next")]
}

// (first slide diagram, optional second slide body)
#let lesson-pages = (
  (l1,),
  (l2a, l2b),
  (l3a, l3b),
  (l4a, l4b),
  (l5a, l5b),
  (l6a, l6b),
  (l7a, l7m, l7b),
  (l8a, l8b, l8c),
  (l9,),
  (l10a, l10b),
)

// ------------------------------------------------------------ models --

#let mrow(name, size, note) = (text(font: mono, size: SMALL, name), text(size: SMALL, size), text(size: SMALL, note))
#let motivation = {
  [One small Rust program, no Python, no GPU. It runs all of these, unchanged:]
  v(8mm)
  grid(columns: (auto, auto, 1fr), column-gutter: 12mm, row-gutter: 4mm,
    ..mrow("SmolLM2-135M", "0.3 GB", "the workshop model"),
    ..mrow("SmolLM2-360M", "0.7 GB", ""),
    ..mrow("SmolLM-135M", "0.5 GB", ""),
    ..mrow("tinyllama-15M", "0.03 GB", "TinyStories"),
    ..mrow("TinyLlama-1.1B-Chat", "2.2 GB", ""),
    ..mrow("Llama-3.2-1B", "2.5 GB", ""),
  )
}

// The same model with Candle's ready-made Llama: examples/minimal.rs, main only.
#let minimal = {
  let lines = read("../examples/minimal.rs").split("\n")
  let start = lines.position(l => l.starts-with("fn main"))
  let body = lines.slice(start).filter(l => l != "").join("\n")
  {
    show raw: set text(size: 12.5pt)
    set par(leading: 0.28em)
    raw(body, lang: "rust", block: true)
  }
}

#let models-ok = grid(columns: (auto, auto, 1fr), column-gutter: 8mm, row-gutter: 4mm,
  ..mrow("SmolLM2-135M, 360M", "0.3, 0.7 GB", "tested"),
  ..mrow("SmolLM-135M, tinyllama-15M", "0.5, 0.03 GB", "tested"),
  ..mrow("TinyLlama-1.1B-Chat", "2.2 GB", "tested"),
  ..mrow("Llama-3.2-1B", "2.5 GB", "tested, loader reads rope_scaling"),
  ..mrow("Falcon3-1B", "3.3 GB", "loader reads head_dim"),
  ..mrow("Llama-3.2-3B, Mistral-7B", "6 to 14 GB", "loader reads several files"),
)
#let models-step = grid(columns: (auto, 1fr), column-gutter: 10mm, row-gutter: 4mm,
  text(font: mono, size: SMALL)[Qwen2.5], text(size: SMALL)[biases on q, k, v: lesson 4 changes],
  text(font: mono, size: SMALL)[Qwen3, OLMo-2], text(size: SMALL)[extra norms on q and k: a new step],
  text(font: mono, size: SMALL)[SmolLM3], text(size: SMALL)[no RoPE in some layers],
  text(font: mono, size: SMALL)[Granite], text(size: SMALL)[extra multipliers],
  text(font: mono, size: SMALL)[Phi-4-mini], text(size: SMALL)[q, k, v in one matrix],
)
