//! Lesson 3: RMSNorm
//!
//! Before each sublayer every token vector is scaled to a common size, so
//! that no layer sees numbers that are much too large or too small:
//!
//!     y = x / sqrt(mean(x^2) + eps) * weight
//!
//! mean over the last dimension (the 576 numbers of one token), `weight`
//! is learned per dimension, `eps` avoids a division by zero.
//!
//! Black box: `candle_nn::ops::rms_norm`, a fused kernel.
//!
//! Hint: `sqr`, `mean_keepdim(D::Minus1)`, `+ eps`, `sqrt`, then
//! `broadcast_div` and `broadcast_mul` (shapes [seq, 576] vs [seq, 1] vs [576]).
#![allow(unused)]

use zero_to_candle::*;

struct Mine;

impl Steps for Mine {
    fn rms_norm(&self, x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
        // TODO lesson 3: compute rms per row, divide, multiply by weight (1 to 3 lines)
        todo!("lesson 3")
    }
}

fn main() -> Result<()> {
    run(Mine)
}
