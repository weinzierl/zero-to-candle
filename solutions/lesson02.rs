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

use zero_to_candle::*;

struct Mine;

impl Steps for Mine {
    fn embed(&self, m: &Model, ids: &Tensor) -> Result<Tensor> {
        Ok(m.embed.index_select(ids, 0)?)
    }
}

fn main() -> Result<()> {
    run(Mine)
}
