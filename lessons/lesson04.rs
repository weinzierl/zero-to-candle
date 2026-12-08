//! Lesson 4: Projections and heads
//!
//! Attention looks at the sequence in several "heads" at once, each with
//! its own small view of 64 numbers. A projection is one matrix multiply;
//! the result is then cut into `heads` slices:
//!
//!     [seq, 576] @ [576, 576]  ->  [seq, 576]  ->  [seq, 9, 64]  ->  [9, seq, 64]
//!
//! The same function makes queries (9 heads) and keys and values (3 heads).
//!
//! Black box: `candle_nn::Linear`, then `chunk` and `stack`.
//!
//! Hint: `linear(x, w)` from the library, `reshape((seq, heads, ()))`
//! (`()` means "work it out"), `transpose(0, 1)`, `contiguous()`.
#![allow(unused)]

use zero_to_candle::*;

struct Mine;

impl Steps for Mine {
    fn project(&self, x: &Tensor, w: &Tensor, heads: usize) -> Result<Tensor> {
        let seq = x.dim(0)?;
        // TODO lesson 4: project, split the last dim into heads, move heads first (1 to 3 lines)
        todo!("lesson 4")
    }
}

fn main() -> Result<()> {
    run(Mine)
}
