//! Lesson 5: RoPE, rotary position embedding
//!
//! Attention alone does not know the order of tokens. RoPE rotates pairs
//! of numbers in every query and key by an angle that grows with the
//! position. A dot product of two rotated vectors then depends only on the
//! distance between the two tokens. Each pair is (i, i + 32): first half
//! with second half. `cos` and `sin` hold the angles, [seq, 32].
//!
//!     (x1, x2)  ->  (x1 cos - x2 sin,  x1 sin + x2 cos)
//!
//! That is the 2D rotation matrix from school, applied 32 times per head.
//!
//! Black box: `candle_nn::rotary_emb::rope`.
//!
//! Hint: `broadcast_mul`, `-`, `+`, then `Tensor::cat(&[a, b], D::Minus1)`.

use zero_to_candle::*;

struct Mine;

impl Steps for Mine {
    fn rope(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let half = x.dim(D::Minus1)? / 2;
        let x1 = x.narrow(D::Minus1, 0, half)?;
        let x2 = x.narrow(D::Minus1, half, half)?;
        let r1 = (x1.broadcast_mul(cos)? - x2.broadcast_mul(sin)?)?;
        let r2 = (x1.broadcast_mul(sin)? + x2.broadcast_mul(cos)?)?;
        Ok(Tensor::cat(&[r1, r2], D::Minus1)?)
    }
}

fn main() -> Result<()> {
    run(Mine)
}
