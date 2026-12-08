//! Lesson 9: Transformer block and residuals
//!
//! A block is attention followed by the MLP. Each of the two is wrapped
//! the same way: normalize, apply, and add the result to the input.
//!
//!     x = x + attention(rms_norm(x))
//!     x = x + mlp(rms_norm(x))
//!
//! The running `x` is the residual stream: each sublayer only adds to it.
//! SmolLM2 stacks 30 such blocks (see `forward` in the library).
//!
//! Hint: `self.attention(m, l, ..)`, `self.mlp(l, ..)`,
//! `self.rms_norm(.., &l.attn_norm, eps)` and `&l.mlp_norm`.
#![allow(unused)]

use zero_to_candle::*;

struct Mine;

impl Steps for Mine {
    fn block(&self, m: &Model, l: &Layer, x: &Tensor) -> Result<Tensor> {
        let eps = m.cfg.rms_norm_eps;
        // TODO lesson 9: two residual updates (1 to 3 lines)
        todo!("lesson 9")
    }
}

fn main() -> Result<()> {
    run(Mine)
}
