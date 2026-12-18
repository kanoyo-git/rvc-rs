#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

cargo build -p nvc-studio --target wasm32-unknown-unknown --profile wasm-release
rm -rf crates/nvc/web/pkg
wasm-bindgen \
  --target web \
  --no-typescript \
  --out-dir crates/nvc/web/pkg \
  --out-name nvc_studio \
  target/wasm32-unknown-unknown/wasm-release/nvc_studio.wasm

if command -v wasm-opt >/dev/null 2>&1; then
  wasm-opt -Oz -o crates/nvc/web/pkg/nvc_studio_bg.wasm crates/nvc/web/pkg/nvc_studio_bg.wasm
fi

ls -lh crates/nvc/web/pkg/
