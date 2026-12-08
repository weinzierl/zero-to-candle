// From Zero to Candle in 10 Easy Steps: workshop slides.
// Build: typst compile slides/slides.typ
// Fonts: Jost (text), IBM Plex Mono (code). Colours: theme.typ.
// Diagram numbers: data.json, from `cargo run --example slide_data`.

#import "theme.typ": *
#import "lessons.typ": lessons
#import "diagrams.typ": *

#import "frame.typ": *
#show: setup

// ------------------------------------------------------------ title --

#slide(bg: primary, fg: white, step: 10)[
  #label[Rust workshop · 60 minutes]
  #v(6mm)
  #text(size: 46pt, weight: 500)[From Zero to Candle]\
  #text(size: 46pt, weight: 500, fill: highlight)[in 10 easy steps]
  #v(5mm)
  Run a downloaded language model, one inference step at a time.
  #v(1fr)
  Ludwig Weinzierl · weinzierlweb.com
]

// ------------------------------------------------------- motivation --

#titled("Why", "Run a real language model", motivation)

// ----------------------------------------------------- how it works --

#titled("How it works", "Replace one black box per lesson", grid(columns: (1fr, 1fr), column-gutter: 12mm,
  [Each lesson runs the whole model. You fill one gap of one to three lines.],
  [
    ```rust
    impl Steps for Mine {
        fn rms_norm(&self, x: &Tensor,
                    w: &Tensor, eps: f64)
            -> Result<Tensor> {
            todo!("lesson 3")
        }
    }
    ```
  ],
))

#titled("How it works", "Same text: your step is right", {
  ```sh
  ./download.sh
  cargo run --bin lesson03
  ```
  v(8mm)
  ```
  reference: "Once upon a time, there was…"
  yours:     "Once upon a time, there was…"
  identical, well done
  ```
})

// --------------------------------------------------------- pictures --

#titled("How to read the pictures", "One box is 64 numbers", reading-boxes)
#titled("How to read the pictures", "Colour is the element type", reading-colours)
#titled("Data types", "Text is bytes", text-bytes)
#titled("Data types", "A character is not a byte", text-chars)
#titled("Data types", "f32", num-f32)
#titled("Data types", "bf16", num-bf16)
#titled("Data types", "Integers", num-ints)
#titled("Data types", "Tensors", num-tensor)

// ------------------------------------------------------------ files --

#titled("The download", "config.json", files-config)
#titled("The download", "tokenizer.json", files-tokenizer)
#titled("The download", "model.safetensors", files-safetensors)
#titled("The download", "One block, 30 times", inside-block)
#titled("The download", "The lookup table", inside-table)

// -------------------------------------------------------------- map --

#titled("The map", "Which steps repeat", {
  let T = box(inset: (top: 2mm), to)
  let row(..items) = grid(columns: items.pos().len(), column-gutter: 1mm, align: horizon, ..items.pos())
  set text(size: SMALL)
  grid(columns: 5, column-gutter: 2mm, align: horizon,
    stack(spacing: 4mm, chip(1)[Tokenize], chip(2)[Embed]),
    to,
    rect(stroke: 2pt + ink, inset: 4mm)[
      #place(top + right, dx: 3mm, dy: -14mm, text(size: 30pt, weight: 700, fill: highlight)[× 30])
      #row(chip(3)[Norm], to, chip(4)[QKV], to, chip(5)[RoPE], to, chip(6)[Scores], to, chip(7)[Softmax], add)
      #v(4mm)
      #row(chip(3)[Norm], to, chip(8)[Feed-forward], add)
    ],
    to,
    stack(spacing: 4mm, chip(3)[Norm], chip(10)[Logits]),
  )
  v(6mm)
  set text(size: BIG)
  grid(columns: (1fr, 1fr, 1fr), column-gutter: 8mm,
    [#add add back to x],
    [all again for each new token],
    [Norm runs 2 × 30 + 1 = 61 times],
  )
})

// ---------------------------------------------------------- lessons --

#for (n, l) in lessons.enumerate(start: 1) {
  let header = grid(columns: (auto, 1fr), column-gutter: 5mm, align: bottom,
    text(size: 46pt, weight: 700, fill: highlight, top-edge: "cap-height", bottom-edge: "baseline")[#n],
    [#grid(columns: (1fr, auto), label[Lesson #n / 10], legend())\ #text(size: 34pt, weight: 500)[#l.title]])
  slide(step: n)[
    #header
    #v(12mm)
    #block(width: 75%, l.idea)
    #v(10mm)
    #if l.math != none { block(l.math) }
    #v(1fr)
    #small[black box: #raw(l.box)]
  ]
  for body in lesson-pages.at(n - 1) {
    slide(step: n)[
      #header
      #v(6mm)
      #body
    ]
  }
}

// ---------------------------------------------------------- minimal --

#titled("Without the ten steps", "The same model in 19 lines", minimal)

// ----------------------------------------------------------- models --

#titled("Other models", "Runs with the same ten steps", models-ok)
#titled("Other models", "Needs a changed step", models-step)

// ---------------------------------------------------------- wrap-up --

#slide(bg: primary, fg: white, step: 10)[
  #label[What we left out]
  #v(6mm)
  #grid(columns: (1fr, 1fr), column-gutter: 14mm, row-gutter: 10mm,
    [*KV cache.* Keep k and v, feed only the new token.],
    [*Sampling.* Temperature, top-k, top-p instead of argmax.],
    [*Precision.* bf16 or quantized weights instead of f32.],
    [*Hardware.* Metal, CUDA, and WASM in the browser.],
  )
  #v(1fr)
  github.com/weinzierl/zero-to-candle
]
