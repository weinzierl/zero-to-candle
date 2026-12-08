#!/bin/sh
# Downloads SmolLM2-135M (base) into models/SmolLM2-135M: three files, about 270 MB.
set -eu
dir=models/SmolLM2-135M
url=https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main
mkdir -p "$dir"
for f in config.json tokenizer.json model.safetensors; do
    echo "fetching $f"
    curl -fL -o "$dir/$f" "$url/$f"
done
