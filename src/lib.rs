//! From zero to Candle in 10 easy steps.
//!
//! This file holds the chores (loading files, the generation loop) and the
//! `Steps` trait. Every method of `Steps` is one inference step. Its default
//! body is the "black box" (mostly a ready-made Candle op). Each lesson
//! overrides exactly one method with your own code and checks that the
//! model still writes the same text.
//!
//! Workshop rule: read `attention` and `forward` at the bottom, but do not
//! peek at the other default bodies before you did the lesson.

use std::path::Path;

pub use anyhow::Result;
pub use candle_core::{D, DType, Device, Tensor};
use candle_nn::{Module, VarBuilder};
pub use tokenizers::Tokenizer;

// ---------------------------------------------------------------- chores --

#[derive(serde::Deserialize)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Missing in most configs: then hidden_size / num_attention_heads.
    pub head_dim: Option<usize>,
    /// Llama 3.x stretches the slow RoPE frequencies; None for SmolLM2.
    pub rope_scaling: Option<RopeScaling>,
}

#[derive(serde::Deserialize)]
pub struct RopeScaling {
    pub rope_type: String,
    pub factor: f64,
    pub low_freq_factor: f64,
    pub high_freq_factor: f64,
    pub original_max_position_embeddings: f64,
}

impl Config {
    pub fn head_dim(&self) -> usize {
        self.head_dim.unwrap_or(self.hidden_size / self.num_attention_heads)
    }
}

/// The weights of one transformer block. Matrices are stored `[out, in]`.
pub struct Layer {
    pub attn_norm: Tensor,
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub o: Tensor,
    pub mlp_norm: Tensor,
    pub gate: Tensor,
    pub up: Tensor,
    pub down: Tensor,
}

pub struct Model {
    pub cfg: Config,
    pub embed: Tensor,   // [vocab, hidden]
    pub layers: Vec<Layer>,
    pub norm: Tensor,    // [hidden]
    pub lm_head: Tensor, // [vocab, hidden]
    pub cos: Tensor,     // [positions, head_dim / 2]
    pub sin: Tensor,     // [positions, head_dim / 2]
}

impl Model {
    /// Reads `config.json` and the weights from `dir`: `model.safetensors`,
    /// or several `model-0000x-of-0000n.safetensors` for bigger models.
    pub fn load(dir: &Path) -> Result<Model> {
        let cfg: Config = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
        let mut files: Vec<_> = std::fs::read_dir(dir)?
            .map(|e| e.map(|e| e.path()))
            .collect::<std::io::Result<_>>()?;
        files.retain(|p| p.extension().is_some_and(|e| e == "safetensors"));
        files.sort();
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&files, DType::F32, &Device::Cpu)? };
        Model::build(cfg, vb)
    }

    /// Same from bytes in memory: also works in the browser (WASM), where
    /// there is no file system. `weights` is one whole safetensors file.
    pub fn from_bytes(config: &[u8], weights: Vec<u8>) -> Result<Model> {
        let cfg: Config = serde_json::from_slice(config)?;
        let vb = VarBuilder::from_buffered_safetensors(weights, DType::F32, &Device::Cpu)?;
        Model::build(cfg, vb)
    }

    fn build(cfg: Config, vb: VarBuilder) -> Result<Model> {
        let (h, i) = (cfg.hidden_size, cfg.intermediate_size);
        let hd = cfg.head_dim();
        let (qo, kv) = (cfg.num_attention_heads * hd, cfg.num_key_value_heads * hd);

        let mut layers = Vec::new();
        for n in 0..cfg.num_hidden_layers {
            let w = |name: &str, shape: (usize, usize)| vb.get(shape, &format!("model.layers.{n}.{name}.weight"));
            let norm = |name: &str| vb.get(h, &format!("model.layers.{n}.{name}.weight"));
            layers.push(Layer {
                attn_norm: norm("input_layernorm")?,
                q: w("self_attn.q_proj", (qo, h))?,
                k: w("self_attn.k_proj", (kv, h))?,
                v: w("self_attn.v_proj", (kv, h))?,
                o: w("self_attn.o_proj", (h, qo))?,
                mlp_norm: norm("post_attention_layernorm")?,
                gate: w("mlp.gate_proj", (i, h))?,
                up: w("mlp.up_proj", (i, h))?,
                down: w("mlp.down_proj", (h, i))?,
            });
        }
        let embed = vb.get((cfg.vocab_size, h), "model.embed_tokens.weight")?;
        let lm_head = match cfg.tie_word_embeddings {
            true => embed.clone(),
            false => vb.get((cfg.vocab_size, h), "lm_head.weight")?,
        };

        // RoPE angle table: position p, pair i turns by p * theta^(-2i / head_dim).
        let freqs: Vec<f32> = (0..hd / 2)
            .map(|i| cfg.rope_theta.powf(-2.0 * i as f64 / hd as f64))
            .map(|f| match &cfg.rope_scaling {
                Some(r) if r.rope_type == "llama3" => llama3_scale(f, r),
                _ => f,
            } as f32)
            .collect();
        let freqs = Tensor::new(freqs, &Device::Cpu)?.unsqueeze(0)?; // [1, hd/2]
        let pos = Tensor::arange(0f32, 4096f32, &Device::Cpu)?.unsqueeze(1)?; // [4096, 1]
        let angles = pos.broadcast_mul(&freqs)?;

        Ok(Model {
            norm: vb.get(h, "model.norm.weight")?,
            cos: angles.cos()?,
            sin: angles.sin()?,
            cfg,
            embed,
            layers,
            lm_head,
        })
    }
}

/// Llama 3 RoPE scaling: slow pairs turn `factor` times slower, fast pairs
/// stay, the band in between is blended.
fn llama3_scale(freq: f64, r: &RopeScaling) -> f64 {
    let wavelen = 2.0 * std::f64::consts::PI / freq;
    let (low, high) = (r.original_max_position_embeddings / r.low_freq_factor, r.original_max_position_embeddings / r.high_freq_factor);
    if wavelen < high {
        freq
    } else if wavelen > low {
        freq / r.factor
    } else {
        let t = (r.original_max_position_embeddings / wavelen - r.low_freq_factor) / (r.high_freq_factor - r.low_freq_factor);
        (1.0 - t) * freq / r.factor + t * freq
    }
}

/// `x @ wᵀ`: a linear layer without bias. `x: [seq, in]`, `w: [out, in]`.
pub fn linear(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    Ok(x.matmul(&w.t()?)?)
}

/// `[n, n]` matrix: 0 where a token may look, -inf where it would see the future.
pub fn causal_mask(n: usize, dev: &Device) -> Result<Tensor> {
    let m: Vec<f32> = (0..n)
        .flat_map(|i| (0..n).map(move |j| if j > i { f32::NEG_INFINITY } else { 0.0 }))
        .collect();
    Ok(Tensor::from_vec(m, (n, n), dev)?)
}

/// Grouped-query attention: `[kv, seq, hd]` -> `[kv * groups, seq, hd]`.
pub fn repeat_heads(x: &Tensor, groups: usize) -> Result<Tensor> {
    let (kv, seq, hd) = x.dims3()?;
    let x = x.unsqueeze(1)?.expand((kv, groups, seq, hd))?.contiguous()?;
    Ok(x.reshape((kv * groups, seq, hd))?)
}

// ---------------------------------------------------- the ten steps --

pub trait Steps {
    /// Lesson 1: text -> token ids.
    fn tokenize(&self, tok: &Tokenizer, text: &str) -> Result<Vec<u32>> {
        let encoding = tok.encode(text, false).map_err(anyhow::Error::msg)?;
        Ok(encoding.get_ids().to_vec())
    }

    /// Lesson 2: token ids `[seq]` -> vectors `[seq, hidden]`.
    fn embed(&self, m: &Model, ids: &Tensor) -> Result<Tensor> {
        let table = candle_nn::Embedding::new(m.embed.clone(), m.cfg.hidden_size);
        Ok(table.forward(ids)?)
    }

    /// Lesson 3: RMSNorm over the last dimension.
    fn rms_norm(&self, x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
        Ok(candle_nn::ops::rms_norm(&x.contiguous()?, weight, eps as f32)?)
    }

    /// Lesson 4: `[seq, hidden]` -> `[heads, seq, head_dim]`.
    fn project(&self, x: &Tensor, w: &Tensor, heads: usize) -> Result<Tensor> {
        let y = candle_nn::Linear::new(w.clone(), None).forward(x)?;
        Ok(Tensor::stack(&y.chunk(heads, 1)?, 0)?)
    }

    /// Lesson 5: rotary position embedding. `x: [heads, seq, hd]`, `cos, sin: [seq, hd/2]`.
    fn rope(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let x = x.unsqueeze(0)?.contiguous()?;
        Ok(candle_nn::rotary_emb::rope(&x, cos, sin)?.squeeze(0)?)
    }

    /// Lesson 6: attention scores `[heads, seq, seq]`, future masked out.
    fn scores(&self, q: &Tensor, k: &Tensor) -> Result<Tensor> {
        let scale = (q.dim(D::Minus1)? as f64).sqrt();
        let s = (q.matmul(&k.t()?)? / scale)?;
        Ok(s.broadcast_add(&causal_mask(s.dim(D::Minus1)?, s.device())?)?)
    }

    /// Lesson 7: softmax over the last dimension.
    fn softmax(&self, x: &Tensor) -> Result<Tensor> {
        Ok(candle_nn::ops::softmax_last_dim(&x.contiguous()?)?)
    }

    /// Lesson 8: SwiGLU feed-forward network.
    fn mlp(&self, l: &Layer, x: &Tensor) -> Result<Tensor> {
        let (gate, up) = (linear(x, &l.gate)?, linear(x, &l.up)?);
        linear(&(gate.silu()? * up)?, &l.down)
    }

    /// Lesson 9: one transformer block.
    fn block(&self, m: &Model, l: &Layer, x: &Tensor) -> Result<Tensor> {
        let eps = m.cfg.rms_norm_eps;
        let x = (x + self.attention(m, l, &self.rms_norm(x, &l.attn_norm, eps)?)?)?;
        Ok((&x + self.mlp(l, &self.rms_norm(&x, &l.mlp_norm, eps)?)?)?)
    }

    /// Lesson 10: last hidden state `[1, hidden]` -> id of the next token.
    fn next_token(&self, m: &Model, last: &Tensor) -> Result<u32> {
        let logits = candle_nn::Linear::new(m.lm_head.clone(), None).forward(last)?;
        let logits = logits.squeeze(0)?.to_vec1::<f32>()?;
        let best = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
        Ok(best.0 as u32)
    }

    // ----------------------------- glue: read these, they are not lessons --

    /// Attention ties lessons 4 to 7 together.
    fn attention(&self, m: &Model, l: &Layer, x: &Tensor) -> Result<Tensor> {
        let c = &m.cfg;
        let seq = x.dim(0)?;
        let (cos, sin) = (m.cos.narrow(0, 0, seq)?, m.sin.narrow(0, 0, seq)?);
        let q = self.rope(&self.project(x, &l.q, c.num_attention_heads)?, &cos, &sin)?;
        let k = self.rope(&self.project(x, &l.k, c.num_key_value_heads)?, &cos, &sin)?;
        let v = self.project(x, &l.v, c.num_key_value_heads)?;
        // Grouped-query attention: several query heads share one key/value head.
        let groups = c.num_attention_heads / c.num_key_value_heads;
        let (k, v) = (repeat_heads(&k, groups)?, repeat_heads(&v, groups)?);
        let weights = self.softmax(&self.scores(&q, &k)?)?; // [heads, seq, seq]
        let out = weights.matmul(&v)?; //                      [heads, seq, hd]
        let out = out.transpose(0, 1)?.reshape((seq, ()))?; // merge heads again
        linear(&out, &l.o)
    }

    /// The whole model: token ids -> id of the next token.
    /// `ids: &[u32]`, length `seq`, each 0 to vocab_size - 1.
    fn forward(&self, m: &Model, ids: &[u32]) -> Result<u32> {
        let seq = ids.len();
        let ids = Tensor::new(ids, &Device::Cpu)?; //    [seq] u32
        let mut x = self.embed(m, &ids)?; //               [seq, hidden] f32
        for layer in 0..m.cfg.num_hidden_layers {
            x = self.block(m, &m.layers[layer], &x)?; //   [seq, hidden] f32
        }
        let last = x.narrow(0, seq - 1, 1)?; //            [1, hidden]: only the last position predicts
        let last = self.rms_norm(&last, &m.norm, m.cfg.rms_norm_eps)?;
        self.next_token(m, &last)
    }
}

/// All black boxes, no own code.
pub struct Reference;
impl Steps for Reference {}

/// Greedy generation: run the whole model once per new token.
/// `prompt`: UTF-8 text of any length. `ids` grows by one u32 per step.
pub fn generate(s: &impl Steps, m: &Model, tok: &Tokenizer, prompt: &str, n: usize) -> Result<String> {
    let mut ids: Vec<u32> = s.tokenize(tok, prompt)?;
    let prompt_len = ids.len();
    for step in 0..n {
        assert_eq!(ids.len(), prompt_len + step); // seq = ids.len()
        let next: u32 = s.forward(m, &ids)?;
        ids.push(next);
    }
    tok.decode(&ids, false).map_err(anyhow::Error::msg)
}

/// Runs reference and your steps on the same prompt and compares the text.
/// Usage: `cargo run --bin lessonNN -- "your prompt"`. Model dir: `$MODEL`.
pub fn run(mine: impl Steps) -> Result<()> {
    let prompt = std::env::args().nth(1).unwrap_or("Once upon a time".into());
    let dir = std::env::var("MODEL").unwrap_or("models/SmolLM2-135M".into());
    let dir = Path::new(&dir);
    let model = Model::load(dir)?;
    let tok = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(anyhow::Error::msg)?;

    let enc = tok.encode(prompt.as_str(), false).map_err(anyhow::Error::msg)?;
    println!("tokens:    {:?}", enc.get_tokens().iter().zip(enc.get_ids()).collect::<Vec<_>>());

    let expected = generate(&Reference, &model, &tok, &prompt, 20)?;
    println!("reference: {expected:?}");
    let got = generate(&mine, &model, &tok, &prompt, 20)?;
    println!("yours:     {got:?}");
    println!("{}", if got == expected { "identical, well done" } else { "DIFFERENT, check your step" });
    Ok(())
}
