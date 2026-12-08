//! The same model with Candle's ready-made Llama, no explicit steps.
//! cargo run --example minimal
use candle_core::{D, DType::F32, Device, Tensor};
use candle_nn::VarBuilder as Vb;
use candle_transformers::models::llama::{Cache, Llama, LlamaConfig};
use tokenizers::Tokenizer;

fn main() -> anyhow::Result<()> {
    let (cpu, e) = (&Device::Cpu, anyhow::Error::msg);
    let r = |f| std::fs::read(format!("models/SmolLM2-135M/{f}"));
    let cfg: LlamaConfig = serde_json::from_slice(&r("config.json")?)?;
    let cfg = cfg.into_config(false);
    let vb = Vb::from_buffered_safetensors(r("model.safetensors")?, F32, cpu)?;
    let model = Llama::load(vb, &cfg)?;
    let tok = Tokenizer::from_bytes(r("tokenizer.json")?).map_err(e)?;
    let enc = tok.encode("Once upon a time", false).map_err(e)?;
    let mut ids = enc.get_ids().to_vec();
    for _ in 0..20 {
        let input = Tensor::new(ids.as_slice(), cpu)?.unsqueeze(0)?;
        let mut cache = Cache::new(false, F32, &cfg, cpu)?;
        let logits = model.forward(&input, 0, &mut cache)?;
        ids.push(logits.squeeze(0)?.argmax(D::Minus1)?.to_scalar()?);
    }
    println!("{}", tok.decode(&ids, false).map_err(e)?);
    Ok(())
}
