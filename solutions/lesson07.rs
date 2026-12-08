//! Lesson 7: Softmax
//!
//! Softmax turns each row of scores into weights that are positive and sum
//! to 1. exp makes everything positive, dividing by the row sum normalizes.
//!
//!     softmax(x)_i = exp(x_i - max) / sum_j exp(x_j - max)
//!
//! Subtracting the row max changes nothing mathematically but keeps exp
//! from overflowing. exp(-inf) = 0, so masked future tokens get weight 0.
//! Afterwards `attention` mixes the values: weights @ v.
//!
//! Black box: `candle_nn::ops::softmax_last_dim`, a fused kernel.
//!
//! Hint: `max_keepdim(D::Minus1)`, `broadcast_sub`, `exp`,
//! `sum_keepdim(D::Minus1)`, `broadcast_div`.

use zero_to_candle::*;

struct Mine;

impl Steps for Mine {
    fn softmax(&self, x: &Tensor) -> Result<Tensor> {
        let e = x.broadcast_sub(&x.max_keepdim(D::Minus1)?)?.exp()?;
        Ok(e.broadcast_div(&e.sum_keepdim(D::Minus1)?)?)
    }
}

fn main() -> Result<()> {
    run(Mine)
}
