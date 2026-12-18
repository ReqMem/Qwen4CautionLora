# Qwen4 caution LoRA

Builds a second GGUF LoRA that puts caution back onto an abliterated Qwen4-35B-A3B.

SC117's P3 adapter removes a rank-2 plane from the residual writers on layers 8–33. That plane is entangled with hedging, so the model answers unknowns in the same assertive register. This script measures a caution direction on the official base model and writes a separate adapter that restores only the part of the P3 delta lying along that direction. It does not merge weights and it does not train.

The P3 file is read and left unchanged. `caution.gguf` is the new adapter.

## Requirements

`measure` runs on a machine with Unsloth and the official base checkpoint. `build` needs only Python, `numpy`, and `gguf`, plus the 69 MB P3 LoRA:

`Qwen4-35B-A3B-abliterated-P3-LoRA-r2-F16.gguf`

from [SC117/Qwen4-35B-A3B-abliterated-UD-GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF).

```text
pip install numpy gguf
```

Unsloth is required only for `measure`.

## Run

```text
python caution_lora.py measure --base unsloth/Qwen4-35B-A3B --out caution-direction.npz
python caution_lora.py report  --p3-lora P3-LoRA-r2-F16.gguf --direction caution-direction.npz
python caution_lora.py build   --p3-lora P3-LoRA-r2-F16.gguf --direction caution-direction.npz --out caution.gguf
```

`measure` loads the base through Unsloth in 16-bit, text only, and reads residuals with forward hooks. Pass `--load-in-4bit` when 16-bit does not fit. 4-bit makes the direction noisier. 8-bit, FP8, and a GGUF quant of the base are not measurement inputs. Measure the official base, not the abliterated checkpoint: that copy already has the plane removed.

`report` prints, per edited layer, how strongly hedge prompts separate from settled facts and what fraction of the P3 delta lies in that direction. Overlap under 0.05 means this LoRA will barely move the model.

`build` writes an F16 LoRA. `--dtype f32` writes F32. Scale 1 is baked in.

## Attach

On a GGUF that already has the abliteration baked in:

```text
llama-server -m SC117-abliterated.gguf --lora caution.gguf
```

If you load official weights plus the P3 LoRA, keep that LoRA and add this file beside it. Do not load `caution.gguf` on the official base alone.

Sweep the restore without rebuilding:

```text
llama-server -m SC117-abliterated.gguf --lora-scaled caution.gguf:0.5
```

The adapter stays F16 or F32. llama.cpp adds it beside the quantized matmul, so the same file loads on the Q4, Q5, Q6, Q8, and IQ SC117 builds.

## What the columns mean

| Column | Meaning |
| --- | --- |
| off / high | Distance between hedge and known activations, thinking off and thinking high |
| s1/s0 | Second thinking mode kept when this is at least 0.30 |
| overlap | Share of the P3 delta that lies along the caution direction |
