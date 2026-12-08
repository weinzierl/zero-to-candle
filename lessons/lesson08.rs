//! Lesson 8: SwiGLU feed-forward
//!
//! Attention lets tokens exchange information. Afterwards every token is
//! processed on its own by a small network: two projections up to 1 536
//! numbers, one of them goes through SiLU and works as a gate for the
//! other, then one projection back down to 576.
//!
//!     mlp(x) = down( silu(gate(x)) * up(x) )
//!     silu(g) = g * sigmoid(g) = g / (1 + exp(-g))
//!
//! Most of the model's weights live here.
//!
//! Black box: `Tensor::silu`.
//!
//! Hint: `neg`, `exp`, `+ 1.0`, `/`, `*`, `linear(.., &l.down)`.
#![allow(unused)]

use zero_to_candle::*;

struct Mine;

impl Steps for Mine {
    fn mlp(&self, l: &Layer, x: &Tensor) -> Result<Tensor> {
        let (gate, up) = (linear(x, &l.gate)?, linear(x, &l.up)?);
        // TODO lesson 8: silu(gate) times up, then project down (1 to 3 lines)
        todo!("lesson 8")
    }
}

fn main() -> Result<()> {
    run(Mine)
}
