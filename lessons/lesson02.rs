//! Lesson 2: Embedding lookup
//!
//! A token id is just a number. The embedding table `m.embed` is a matrix
//! [vocab, hidden] = [49 152, 576]: row i is the learned vector for token i.
//! "Embedding" means nothing more than picking rows.
//!
//!     ids [seq]  ->  x [seq, 576]
//!
//! Black box: `candle_nn::Embedding`.
//!
//! Hint: `Tensor::index_select(&ids, dim)`.
#![allow(unused)]

use zero_to_candle::*;

struct Mine;

impl Steps for Mine {
    fn embed(&self, m: &Model, ids: &Tensor) -> Result<Tensor> {
        // TODO lesson 2: pick one row of m.embed per id (1 to 3 lines)
        todo!("lesson 2")
    }
}

fn main() -> Result<()> {
    run(Mine)
}
