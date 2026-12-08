//! Lesson 1: Text to token ids
//!
//! The model never sees letters. A tokenizer cuts text into pieces from a
//! fixed vocabulary (49 152 pieces for SmolLM2) and replaces each piece by
//! its row number. Frequent words are one piece, rare words several, and
//! " Paris" with a leading space is a different piece than "Paris".
//! `run` prints the pieces of your prompt, have a look ("Ġ" marks a
//! leading space).
//!
//! Black box: `Tokenizer::encode` does the byte-pair merging for us.
//!
//! Hint: `tok.encode(text, false)` returns an `Encoding` (false: no special
//! tokens). Its error needs `.map_err(anyhow::Error::msg)`. `get_ids()`
//! gives the ids.

use zero_to_candle::*;

struct Mine;

impl Steps for Mine {
    fn tokenize(&self, tok: &Tokenizer, text: &str) -> Result<Vec<u32>> {
        let encoding = tok.encode(text, false).map_err(anyhow::Error::msg)?;
        Ok(encoding.get_ids().to_vec())
    }
}

fn main() -> Result<()> {
    run(Mine)
}
