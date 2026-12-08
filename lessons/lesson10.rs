//! Lesson 10: Logits and the next token
//!
//! Only the last position predicts the next token. Its vector times the
//! output matrix `m.lm_head` [vocab, 576] gives one score per vocabulary
//! entry: the logits. SmolLM2 reuses the embedding table here (tied
//! weights). Greedy decoding picks the highest score; `generate` appends
//! it and runs the whole model again.
//!
//!     last [1, 576] @ lm_headT [576, 49 152]  ->  logits [1, 49 152]  ->  argmax
//!
//! Black box: `candle_nn::Linear`, then a max search in plain Rust.
//!
//! Hint: `linear`, `argmax(D::Minus1)`, `squeeze(0)`, `to_scalar::<u32>()`.
//!
//! Bonus, after it matches: divide the logits by a temperature, softmax,
//! and sample. The text will no longer match the reference, that is the
//! point.
#![allow(unused)]

use zero_to_candle::*;

struct Mine;

impl Steps for Mine {
    fn next_token(&self, m: &Model, last: &Tensor) -> Result<u32> {
        // TODO lesson 10: logits, then the index of the largest (1 to 3 lines)
        todo!("lesson 10")
    }
}

fn main() -> Result<()> {
    run(Mine)
}
