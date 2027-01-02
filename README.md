# krea2-gufo-extension

Native ROCm/HIP **Krea 2 (Turbo & Raw)** image generation extension for [Gufo](https://github.com/gufo-org/gufo), tuned for AMD RDNA 3.5 (`gfx1151` / Strix Halo).

## Sample Output

![Krea 2 Turbo generated on AMD Strix Halo gfx1151 with krea2-gufo-extension](assets/sample_denim_jacket.jpg)

> **Prompt:** `A candid street photograph of an old vintage denim jacket hanging on a weathered wooden chair in warm afternoon sunlight, 35mm film grain`  
> **Settings:** `Krea-2-Turbo` (BF16, lossless), `1024×1024`, `8 steps`, `seed 42` — **31.4 s** warm on AMD Strix Halo (`gfx1151`)

---

## Performance (`1024×1024`, 8 steps, Krea 2 Turbo on `gfx1151`)

| Runtime / Mode | Prompt | Denoise (8 steps) | VAE | **Total (warm)** | Resident VRAM | Speedup vs. Unsloth |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch Diffusers (`bf16`, ROCm) | 0.85 s | 146.0 s | *(MIOpen JIT)* | > 150 s | ~33 GiB | 0.4× |
| Unsloth Studio | — | — | — | ~60 s | — | 1.0× |
| **Gufo `krea2` BF16 (default)** | **78 ms** | **30.8–31.4 s** | **479 ms** | **~31.4–31.9 s** | 31.4 GiB | **~1.9×** (lossless) |
| **Gufo `krea2` W8A8 INT8 (`--krea2-quant int8`)** | **78 ms** | 35.0 s | 468 ms | **35.5 s** | **20.1 GiB** (−11.3 GiB) | **~1.7×** |
| **Gufo `krea2` BF16 + LoRA (`darkbrush`, r=32)** | 78 ms | **31.1 s** | 479 ms | **~31.7 s** | 31.4 GiB | **0% runtime overhead** |

## Numerical Parity vs. `diffusers.Krea2Pipeline`

Verified layer-by-layer on identical prompt & initial latent noise (`seed 42`, `1024×1024`):

| Stage | Cosine Similarity |
|---|---:|
| 36-layer Qwen3-VL text encoder (zero-padding compact pass) | `0.999945` |
| `Krea2TextFusion` (layerwise + projector + refiner) | `0.999989` |
| `Krea2TransformerBlock` 0 (`dit.step0.block.0`) | `0.999990` |
| `Krea2TransformerBlock` 27 (`dit.step0.block.27`) | `0.999757` |
| `Krea2FinalLayer` output velocity (`dit.step0.velocity`) | `0.999889` |
| W8A8 INT8 vs. BF16 (`dit.step0.velocity`) | `0.998368` |

## Architecture & Kernel Highlights

- **Zero-padding Qwen3-VL text encoding:** Runs `[prefix | prompt | suffix]` without middle padding (mathematically equivalent to Diffusers' cumulative-valid-token `position_ids`), cutting prompt encoding to **78 ms** (~11× faster than PyTorch).
- **Cached Text Fusion & 3D RoPE:** Runs `Krea2TextFusion` (2 layerwise + projector + 2 refiner blocks) and `Krea2TextProjection` once per prompt instead of every denoising step.
- **RDNA 3.5 BF16 & INT8 WMMA Kernels (0 VGPR spills):**
  - `DenseProjection` + fused `GatedProjection` (SwiGLU + `PackDense16` output) on `v_wmma_f32_16x16x16_bf16_w32`.
  - Native 4:1 GQA FlashAttention-2 (`FusedAttentionGqa`) using BF16 WMMA for both `QK^T` and `P@V`, hardware `exp2f`, bank-conflict-free LDS, and fused `sigmoid(gate)` epilogue.
  - Fused `ZeroRmsRotary128` directly into head-major layout and fused `GateResidualZeroRmsModulate6144`.
  - Optional per-row symmetric W8A8 INT8 WMMA (`--krea2-quant int8`, `v_wmma_i32_16x16x16_iu8_w32`) on the 28 DiT blocks, saving **11.3 GiB VRAM**.
- **Native LoRA, Img2Img & Single-File ComfyUI DiT Override:**
  - Supports `--lora name=path.safetensors`, `/sdapi/v1/loras`, Diffusers and ComfyUI PEFT/DoRA adapters (`transformer_blocks.*` and `blocks.*` / `txtfusion.*`, verified with `krea/Krea-2-LoRA-darkbrush`, 264 targets, as well as ComfyUI-layout LoRAs), `init_image` + `strength` img2img, and CFG (`guidance_scale`) for Krea 2 Raw.
  - Supports `--krea2-transformer /path/to/dit.safetensors` to swap only the DiT weights with any Diffusers or ComfyUI single-file checkpoint (`model.diffusion_model.*`, `diffusion_model.*`, or bare `blocks.*`) while reusing the base Qwen3-VL text encoder, tokenizer, and VAE without duplicating files.

## Build

Requires Gufo `>= 0.3.73` with ROCm/HIP (`gfx1151`):

```bash
cmake -S /path/to/gufo -B /path/to/gufo/build/krea2-release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=OFF \
  -DENGINE_ENABLE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DGUFO_EXTENSIONS="krea2;qwen_image_21" \
  -DGUFO_EXTENSIONS_FROM_LOCK=OFF \
  -DGUFO_EXTENSION_DIRS=/path/to/krea2-gufo-extension
cmake --build /path/to/gufo/build/krea2-release --target gufo
```

## Serve

```bash
# Lossless BF16 (~31.4 s warm, 31.4 GiB VRAM):
gufo serve image \
  -m /path/to/Krea-2-Turbo \
  --served-model-name "Krea-2-Turbo" \
  --krea2-quant bf16 \
  --lora darkbrush=/path/to/darkbrush.safetensors \
  -i 127.0.0.1 -p 8094

# VRAM-saving W8A8 INT8 (35.5 s warm, 20.1 GiB VRAM):
gufo serve image \
  -m /path/to/Krea-2-Turbo \
  --served-model-name "Krea-2-Turbo" \
  --krea2-quant int8 \
  -i 127.0.0.1 -p 8094

# Swap in a ComfyUI / Diffusers single-file DiT checkpoint (reusing base text encoder + VAE):
gufo serve image \
  -m /path/to/Krea-2-Turbo \
  --krea2-transformer /path/to/custom-krea2-dit.safetensors \
  --served-model-name "Krea-2-Custom" \
  --krea2-quant bf16 \
  -i 127.0.0.1 -p 8094
```

Compatible out of the box with [gufo-image-studio](https://github.com/accemlcc/gufo-image-studio) (`/v1/images/generations`, `/sdapi/v1/loras`, `/health`).

### Load a LoRA without restarting the server

Gufo 0.45.0 only registers image LoRAs at startup. To enable runtime
registration, apply `patches/gufo-0.45.0-image-lora.patch` in a Gufo v0.45.0
source checkout, then build Gufo with Krea 2 as shown above.

```sh
git apply /path/to/krea2-gufo-extension/patches/gufo-0.45.0-image-lora.patch
```

Start the rebuilt binary with the LoRA directory:

```sh
GUFO_IMAGE_LORA_DIR=/models/krea2-loras gufo serve image \
  -m /path/to/Krea-2-Turbo -i 127.0.0.1 -p 8094
```

Place a trusted `darkbrush.safetensors` file directly in that directory, then
register it by name:

```sh
curl --fail-with-body http://127.0.0.1:8094/sdapi/v1/load-lora \
  -H 'Content-Type: application/json' -d '{"name":"darkbrush"}'
curl --fail-with-body http://127.0.0.1:8094/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"A cabin in a forest","size":"256x256","steps":2,"loras":[{"name":"darkbrush","scale":0.8}]}'
```

Registration returns `201` and adds the adapter to `GET /sdapi/v1/loras`.
It does not apply the adapter by default. Use `"loras":[]` to generate
without adapters. A duplicate name or filename returns `409`; a missing
file returns `404`. To load a different file under the same name, restart
the server. Runtime registrations do not survive a restart.

The endpoint is disabled unless `GUFO_IMAGE_LORA_DIR` is set. Use a directory
only trusted operators can write to, and restrict access to the load endpoint
if you expose the server.

### Use ComfyUI safetensors without converting them

Create `krea2_comfyui.json` in a separate model directory. Point it at your existing files with absolute paths or paths relative to that directory:

```json
{
  "model": "krea-2-turbo",
  "transformer": "/models/Krea-2-Turbo/transformer/krea2_turbo_finalcut_V_int8_convrot.safetensors",
  "text_encoder": "/models/Krea-2-Turbo/text_encoder/qwen3vl_4b_fp8_scaled.safetensors",
  "vae": "/models/Krea-2-Turbo/vae/qwen_image_vae.safetensors",
  "tokenizer": "/path/to/ComfyUI/comfy/text_encoders/qwen25_tokenizer"
}
```

Run `gufo serve image -m /path/to/model-directory -i 127.0.0.1 -p 8094`. Use the Qwen3-VL tokenizer from your ComfyUI checkout, or the matching `tokenizer.json`. The model field selects Turbo or Raw defaults; set it to match the checkpoint.

Gufo detects ConvRot and unrotated `int8_tensorwise` projections from the DiT tensors. Both keep their original INT8 weights for matrix multiplication. Omit `--krea2-quant int8`, which quantizes a floating-point DiT. Non-quantized FP16 DiT weights and scaled FP8 Qwen weights load into the existing BF16 execution path; FP32 normalization and modulation reads preserve the original FP16 values. Standard low-rank LoRAs can stack per image without changing the INT8 base. Gufo rejects DoRA and dense-diff patches targeting INT8 weights; the Diffusers path still supports them.

### Beta schedule and ER SDE

Start the server with `--krea2-scheduler beta` for Euler + Beta, or add `--krea2-sampler er_sde` for ER SDE + Beta. Request `steps: 10` and `guidance_scale: 1` at `/v1/images/generations` for Turbo. Omit both flags to keep the existing Euler schedule.

Gufo 0.45.0 doesn't forward HTTP sampler or scheduler fields. Select them at startup, or pass `SamplingOptions` per call to the extension's C++ `Model::Generate`. The development runner accepts `--sampler` and `--scheduler` per invocation.

## License

MIT (see [LICENSE](LICENSE) and [LICENSES/gufo.txt](LICENSES/gufo.txt)).
