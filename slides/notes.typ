// Speaker notes, kept apart from the audience slides.
// Build: typst compile slides/notes.typ

#import "lessons.typ": lessons

#set page(paper: "a4", margin: 22mm)
#set text(font: "Jost", size: 11pt)
#show raw: set text(font: "IBM Plex Mono", size: 9.5pt)

#text(size: 20pt, weight: 500)[From Zero to Candle: speaker notes]

60 minutes: 5 intro, 10 × 5 lessons, 5 wrap-up. Every run prints the
reference first (about 5 s), then the attendee's version.

#for (n, l) in lessons.enumerate(start: 1) [
  #v(4mm)
  *#n. #l.title* #h(1fr) #raw("cargo run --bin lesson" + if n < 10 { "0" } else { "" } + str(n))\
  #l.note
]
