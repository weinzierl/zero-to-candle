// Extra frames for the walkthrough video: terminal output and the code of
// every lesson, before (the gap) and after (filled in). Same look as the slides.
// Build: typst compile --root .. video/frames.typ 'video/build/frame-{p}.png'

#import "../slides/theme.typ": *
#import "../slides/frame.typ": *
#import "../slides/lessons.typ": lessons
#show: setup

// the `impl Steps for Mine { ... }` block of a lesson file
#let impl-block(path) = {
  let lines = read(path).split("\n")
  let start = lines.position(l => l.starts-with("impl Steps"))
  let end = start + lines.slice(start).position(l => l == "}")
  lines.slice(start, end + 1)
}

// long comments wrapped at about 58 characters, same indentation
#let wrap(lines) = {
  let out = ()
  for l in lines {
    let t = l.trim(at: start)
    if t.starts-with("//") and l.len() > 76 {
      let indent = l.slice(0, l.len() - t.len())
      let cur = indent + "//"
      for w in t.slice(2).trim().split(" ") {
        if cur.len() + w.len() + 1 > 76 { out.push(cur); cur = indent + "//" }
        cur += " " + w
      }
      out.push(cur)
    } else { out.push(l) }
  }
  out
}

// changed lines are bold and marked with ▸ (shape, not colour)
#let code(lines, marked) = grid(columns: (7mm, auto), row-gutter: 0.55em,
  ..wrap(lines).map(l => {
    let m = marked(l)
    (text(font: mono, size: 14pt, if m [▸]),
     text(font: mono, size: 14pt, weight: if m { 700 } else { 400 }, l.replace(" ", "\u{00A0}")))
  }).flatten())

#let term(lines) = block(fill: ink, inset: 6mm, width: 100%,
  text(font: mono, size: SMALL, fill: cream, lines.join("\n").split("\n").map(l => l.replace(" ", "\u{00A0}")).join([\ ])))

#titled("How it works", "Before: the gap is empty", term((
  "$ cargo run --bin lesson03",
  "reference: \"Once upon a time, there was a little girl named Lily…\"",
  "",
  "thread 'main' panicked at lessons/lesson03.rs:24:9:",
  "not yet implemented: lesson 3",
)))

#titled("How it works", "After: the gap is filled", term((
  "$ cargo run --bin lesson03",
  "reference: \"Once upon a time, there was a little girl named Lily…\"",
  "yours:     \"Once upon a time, there was a little girl named Lily…\"",
  "identical, well done",
)))

#for (n, l) in lessons.enumerate(start: 1) {
  let file = "lesson" + (if n < 10 { "0" } else { "" }) + str(n) + ".rs"
  let before = impl-block("build/src/lessons/" + file)
  let after = impl-block("build/src/solutions/" + file)
  titled("Lesson " + str(n) + " / 10 · code", "lessons/" + file + ": the gap", step: n,
    code(before, l => l.contains("TODO") or l.contains("todo!") or l.trim().starts-with("//")))
  titled("Lesson " + str(n) + " / 10 · code", "solutions/" + file + ": filled in", step: n,
    code(after, l => not before.contains(l)))
}
