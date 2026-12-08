# From Zero to Candle in 10 Easy Steps

A 60 minute workshop: run SmolLM2-135M (a small Llama-style language model)
with [Candle](https://github.com/huggingface/candle), writing every inference
step yourself, one step per lesson.

## Setup

```sh
./download.sh                 # 3 files, about 270 MB, into models/SmolLM2-135M
cargo run --bin solution01    # first build takes a few minutes
```

## How it works

`src/lib.rs` holds the chores (reading `config.json`, `model.safetensors`
and `tokenizer.json`, the generation loop) and the `Steps` trait. Every
method of `Steps` is one inference step, and its default body is a black
box, mostly a ready-made Candle op.

Each lesson overrides exactly one method. Fill the `TODO` (one to three
lines), then:

```sh
cargo run --bin lesson03 -- "Once upon a time"
```

The program generates 20 tokens with the reference and with your code and
compares the text. Same text: your step is right. Stuck: `cargo run --bin
solution03`, source in `solutions/`.

| # | Step | Black box replaced |
|---|------|--------------------|
| 1 | Text to token ids | `Tokenizer::encode` |
| 2 | Embedding lookup | `candle_nn::Embedding` |
| 3 | RMSNorm | `candle_nn::ops::rms_norm` |
| 4 | Projections and heads | `candle_nn::Linear`, `chunk`, `stack` |
| 5 | RoPE | `candle_nn::rotary_emb::rope` |
| 6 | Attention scores and causal mask | none |
| 7 | Softmax | `candle_nn::ops::softmax_last_dim` |
| 8 | SwiGLU feed-forward | `Tensor::silu` |
| 9 | Transformer block and residuals | none |
| 10 | Logits and next token | `candle_nn::Linear`, max search |

Read `attention` and `forward` at the end of `Steps` before lesson 4: they
glue the steps together. Do not peek at the other default bodies.

## Without the ten steps

`examples/minimal.rs` runs the same model with Candle's ready-made Llama
(`candle-transformers`) in 19 lines of `main`, and writes the same story:

```sh
cargo run --example minimal
```

## Other models

`MODEL=models/xyz cargo run --bin solution10` with `config.json`,
`tokenizer.json` and the `.safetensors` file(s) in `models/xyz`.

| Model | Status |
|-------|--------|
| SmolLM2-135M, -360M, SmolLM-135M, nickypro/tinyllama-15M, TinyLlama-1.1B-Chat | tested, run as is |
| Llama-3.2-1B (unsloth mirror) | tested; needs `rope_scaling` in the loader (done) |
| Falcon3-1B | explicit `head_dim` (done in the loader); not run here |
| Llama-3.2-3B, Mistral-7B-v0.3, DeepSeek-R1-Distill-Llama-8B | weights in several files (done in the loader); not run here |
| Qwen2.5 | needs biases in lesson 4 |
| Qwen3, OLMo-2, SmolLM3, Granite, Phi-4-mini | need a changed or extra step |

Only `Model::load` changed for the loader cases; the ten steps did not.

## WASM

The library builds for the browser:

```sh
rustup target add wasm32-unknown-unknown
cargo build --lib --target wasm32-unknown-unknown
```

There is no file system there: fetch the files yourself and call
`Model::from_bytes(config, weights)` and `Tokenizer::from_bytes(..)`.
`.cargo/config.toml` sets the `getrandom` backend the tokenizer needs.

## Slides

```sh
typst compile --root . slides/slides.typ   # 52 slides, Jost and IBM Plex Mono
typst compile --root . slides/notes.typ    # speaker notes, separate PDF
cargo run --example slide_data     # refresh slides/data.json from the model
```

The diagrams use real numbers from the model, stored in `slides/data.json`.
Colours are defined once in `slides/theme.typ`.
