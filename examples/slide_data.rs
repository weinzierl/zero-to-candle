//! Writes slides/data.json: real numbers from the model for the slide diagrams.
//!
//!     cargo run --example slide_data
//!
//! `Spy` uses the reference for every step but keeps copies of what it saw.
//! The same trick works for your own debugging: wrap a step, record, return.

use std::cell::RefCell;
use std::io::Read;

use serde_json::{Value, json};
use zero_to_candle::*;

const SHORT: &str = "Once upon a time";
const LONG: &str = "Once upon a time, there was a little girl named Lily.";
const LAYER: usize = 16; // a "previous token" head, shown on the slides
const HEAD: usize = 0;

#[derive(Default)]
struct Spy {
    norm: RefCell<Vec<(Tensor, Tensor)>>, // (input, output) of every RMSNorm
    scores: RefCell<Vec<Tensor>>,         // one per layer
    probs: RefCell<Vec<Tensor>>,          // one per layer
    logits: RefCell<Option<Tensor>>,
}

impl Steps for Spy {
    fn rms_norm(&self, x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
        let y = Reference.rms_norm(x, w, eps)?;
        self.norm.borrow_mut().push((x.clone(), y.clone()));
        Ok(y)
    }
    fn scores(&self, q: &Tensor, k: &Tensor) -> Result<Tensor> {
        let s = Reference.scores(q, k)?;
        self.scores.borrow_mut().push(s.clone());
        Ok(s)
    }
    fn softmax(&self, x: &Tensor) -> Result<Tensor> {
        let p = Reference.softmax(x)?;
        self.probs.borrow_mut().push(p.clone());
        Ok(p)
    }
    fn next_token(&self, m: &Model, last: &Tensor) -> Result<u32> {
        *self.logits.borrow_mut() = Some(linear(last, &m.lm_head)?.squeeze(0)?);
        Reference.next_token(m, last)
    }
}

fn row(t: &Tensor, i: usize, n: usize) -> Result<Vec<f32>> {
    Ok(t.get(i)?.narrow(0, 0, n)?.to_vec1()?)
}

/// -inf is not valid JSON, masked entries become null.
fn matrix(t: &Tensor) -> Result<Value> {
    let rows: Vec<Vec<f32>> = t.to_vec2()?;
    Ok(rows.iter().map(|r| r.iter().map(|v| if v.is_finite() { json!(v) } else { Value::Null }).collect::<Vec<_>>()).collect::<Vec<_>>().into())
}

fn main() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var("MODEL").unwrap_or("models/SmolLM2-135M".into()));
    let model = Model::load(&dir)?;
    let tok = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(anyhow::Error::msg)?;
    let pieces = |ids: &[u32]| -> Vec<String> { ids.iter().map(|&i| tok.id_to_token(i).unwrap_or_default()).collect() };

    // Short prompt: embedding rows, first RMSNorm, logits.
    let spy = Spy::default();
    let ids = spy.tokenize(&tok, SHORT)?;
    let next = spy.forward(&model, &ids)?;
    let (x, y) = spy.norm.borrow()[0].clone(); // block 0, input is the embedding
    let last = ids.len() - 1;
    let logits = spy.logits.borrow().clone().unwrap();
    let probs: Vec<f32> = candle_nn::ops::softmax_last_dim(&logits)?.to_vec1()?;
    let mut top: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
    top.sort_by(|a, b| b.1.total_cmp(&a.1));
    let top: Vec<Value> = top[..8].iter().map(|&(i, p)| json!([pieces(&[i as u32])[0], p, i])).collect();
    let embed: Vec<Vec<f32>> = ids.iter().map(|&i| row(&model.embed, i as usize, 24)).collect::<Result<_>>()?;

    // Long prompt: one attention head.
    let spy_long = Spy::default();
    let ids_long = spy_long.tokenize(&tok, LONG)?;
    spy_long.forward(&model, &ids_long)?;
    let scores = matrix(&spy_long.scores.borrow()[LAYER].get(HEAD)?)?;
    let attn = matrix(&spy_long.probs.borrow()[LAYER].get(HEAD)?)?;

    // The file itself: 8 bytes header length, JSON header, raw tensor bytes.
    let mut f = std::fs::File::open(dir.join("model.safetensors"))?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len)?;
    let mut header = vec![0u8; u64::from_le_bytes(len) as usize];
    f.read_exact(&mut header)?;
    let header: serde_json::Map<String, Value> = serde_json::from_slice(&header)?;
    let tensors: Vec<Value> = header
        .iter()
        .filter(|(k, _)| !k.starts_with("model.layers.") || k.starts_with("model.layers.0."))
        .filter(|(k, _)| *k != "__metadata__")
        .map(|(k, v)| json!({"name": k, "dtype": v["dtype"], "shape": v["shape"]}))
        .collect();
    let tj: Value = serde_json::from_slice(&std::fs::read(dir.join("tokenizer.json"))?)?;
    let config: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;

    let data = json!({
        "prompt": SHORT, "tokens": pieces(&ids), "ids": ids,
        "next": pieces(&[next])[0], "next_id": next, "top": top,
        "embed": embed,
        "bits": {"value": embed[0][0], "f32": format!("{:032b}", embed[0][0].to_bits())},
        "norm": {"token": last, "before": row(&x, last, 48)?, "after": row(&y, last, 48)?,
                 "rms": x.get(last)?.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>()?,
                 "weight": model.layers[0].attn_norm.narrow(0, 0, 48)?.to_vec1::<f32>()?},
        "attention": {"prompt": LONG, "tokens": pieces(&ids_long), "layer": LAYER, "head": HEAD,
                      "scores": scores, "probs": attn},
        "file": {"bytes": std::fs::metadata(dir.join("model.safetensors"))?.len(),
                 "header_bytes": u64::from_le_bytes(len), "metadata": header["__metadata__"],
                 "count": header.len() - 1, "tensors": tensors},
        "tokenizer": {"type": tj["model"]["type"], "vocab": tj["model"]["vocab"].as_object().map(|v| v.len()),
                      "merges": tj["model"]["merges"].as_array().map(|v| v.len()),
                      "special": tj["added_tokens"].as_array().map(|v| v.len())},
        "config": config,
    });
    std::fs::write("slides/data.json", serde_json::to_string_pretty(&data)?)?;
    println!("wrote slides/data.json (next token after {SHORT:?}: {:?})", data["next"]);
    Ok(())
}
