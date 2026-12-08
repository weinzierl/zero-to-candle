//! Lesson 6: Attention scores and causal mask
//!
//! Every token asks a question (query q) and offers a label (key k). The
//! dot product of q and k says how well they match: one matrix multiply
//! gives all pairs at once.
//!
//!     q [9, seq, 64] @ kT [9, 64, seq]  ->  scores [9, seq, seq]
//!
//! Divide by sqrt(64) so the scores stay in a range where softmax is not
//! saturated. A token must not look into the future: add the causal mask,
//! 0 on and below the diagonal, -inf above.
//!
//! Hint: `k.t()` swaps the last two dims, `causal_mask(n, device)` is in the
//! library, `broadcast_add`.

use zero_to_candle::*;

struct Mine;

impl Steps for Mine {
    fn scores(&self, q: &Tensor, k: &Tensor) -> Result<Tensor> {
        let scale = (q.dim(D::Minus1)? as f64).sqrt();
        let s = (q.matmul(&k.t()?)? / scale)?;
        Ok(s.broadcast_add(&causal_mask(s.dim(D::Minus1)?, s.device())?)?)
    }
}

fn main() -> Result<()> {
    run(Mine)
}
