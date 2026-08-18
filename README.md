# Qwen3.8-27B Q5 on 16 GB VRAM with llama.cpp

Run **Qwen3.8-27B** at Q5 quality on a **16 GB GPU** with a **131K context window** using selective FFN CPU offloading in `llama.cpp`.

Instead of offloading entire transformer blocks with `--n-gpu-layers`, this configuration keeps the GPU-sensitive parts of the model on the GPU while moving selected **FFN tensors** to system RAM.

On the hardware used for testing, this configuration reaches approximately:

```text
Generation: ~16 tokens/s
Context:    131,072 tokens
Quant:      AD-Q5_K-Q4_K
VRAM:       16 GB
```

## Why this exists

A 27B dense Q5 model does not fit entirely inside 16 GB of VRAM, especially when using a large KV cache.

The traditional solution is to reduce:

```bash
--n-gpu-layers
```

This works, but entire transformer blocks are then moved to the CPU, including components that are much more expensive to execute across the CPU/GPU boundary.

This configuration takes a different approach:

```bash
--n-gpu-layers 999
--fit off
--override-tensor 'blk\.([0-9]|[1-2][0-9]|3[0-8])\.ffn_.*=CPU'
```

All logical layers are initially targeted at the GPU, while only the FFN tensors from blocks `0-38` are explicitly placed on the CPU.

This allows attention-related tensors and other GPU-friendly operations to remain on the GPU while system RAM handles the portion of the model that does not fit in VRAM.

---

## Tested configuration

This setup was tested with:

```text
GPU:     NVIDIA RTX 4090 Laptop GPU
VRAM:    16 GB
CPU:     Intel Core i9-14900HX
RAM:     64 GB DDR5-5600
OS:      Windows 11
Backend: Vulkan
Runtime: llama.cpp
```

Model:

```text
Qwen3.8-27B-AD-Q5_K-Q4_K.gguf
```

Observed generation speed:

```text
~16 tokens/s
```

with:

```text
131,072 token context
Q4_0 K cache
Q4_0 V cache
MTP speculative decoding
```

Performance depends heavily on hardware, memory bandwidth, `llama.cpp` version, prompt length, MTP acceptance rate, and the amount of context already occupied.

---

# Configuration see the .sh file on this repo


# Usage

Make the script executable if necessary:

```bash
chmod +x qwen.sh
```

Run the interactive CLI:

```bash
bash qwen.sh cli
```

Run the OpenAI-compatible server:

```bash
bash qwen.sh server
```

The server will listen on:

```text
http://localhost:8080
```

or, because the script uses:

```bash
--host 0.0.0.0
```

it can also be reached from other devices on the local network if permitted by the operating system firewall.

---

# How selective FFN offloading works

A transformer block contains several different groups of tensors.

Conceptually:

```text
Transformer Block
│
├── Attention / recurrent components
│
├── Normalization
│
└── FFN
    ├── gate
    ├── up
    └── down
```

A conventional partial GPU offload such as:

```bash
--n-gpu-layers 40
```

places complete blocks on either the CPU or GPU.

With selective tensor placement:

```bash
--n-gpu-layers 999
--override-tensor '...ffn_.*=CPU'
```

the model can instead look more like:

```text
GPU
├── Attention
├── recurrent / GDN components
├── normalization
├── KV cache
└── FFN tensors that fit

CPU / System RAM
└── selected FFN tensors
```

This matters because moving entire blocks to the CPU can introduce substantially more CPU/GPU synchronization and memory traffic than necessary.

For dense models that are just slightly too large for VRAM, selective FFN placement can therefore be significantly faster.

---

# Current FFN split

The current regular expression:

```bash
'blk\.([0-9]|[1-2][0-9]|3[0-8])\.ffn_.*=CPU'
```

matches:

```text
blk.0
...
blk.38
```

for FFN tensors only.

That means:

```text
39 FFN blocks -> CPU
remaining FFN -> GPU when possible
```

This is an intentionally aggressive hybrid configuration designed to make the Q5 model coexist with a large 131K KV cache inside a 16 GB VRAM budget.

---

# Context size

The configuration uses:

```bash
--ctx-size 131072
```

which corresponds to:

```text
128 Ki tokens
```

A larger context consumes additional VRAM because the KV cache grows with the context allocation.

For example, increasing the context to:

```bash
--ctx-size 147000
```

or:

```bash
--ctx-size 196608
```

may require moving additional model tensors to system RAM.

That can noticeably reduce generation speed.

For this particular machine, **131072 is currently a good balance between context capacity and generation performance**.

---

# KV cache

Both KV caches are quantized:

```bash
--cache-type-k q4_0
--cache-type-v q4_0
```

This is important when targeting very large contexts on a 16 GB GPU.

Higher precision KV formats consume considerably more VRAM and may force additional model weights onto the CPU.

---

# MTP speculative decoding

The configuration enables Qwen's MTP speculative decoding:

```bash
--spec-type draft-mtp
--spec-draft-n-max 4
```

with quantized draft KV:

```bash
--spec-draft-type-k q4_0
--spec-draft-type-v q4_0
```

and:

```bash
--spec-draft-p-min 0.75
```

MTP can improve effective generation speed when draft-token acceptance is high.

However, the speculative context also consumes VRAM.

If the model fails during startup with an error similar to:

```text
failed to allocate buffer for kv cache
failed to create MTP context
```

the model itself may already fit, while there is insufficient VRAM left for the MTP context.

Possible solutions include:

```text
1. Offload one additional FFN block to CPU
2. Reduce context size
3. Reduce speculative draft depth
4. Reduce batch / micro-batch size
```

---

# Tuning the FFN split

The most important tuning parameter for a 16 GB GPU is:

```bash
--override-tensor
```

The current configuration offloads blocks `0-38`.

To keep one additional FFN block on the GPU:

### 38 CPU FFNs

Blocks `0-37`:

```bash
--override-tensor 'blk\.([0-9]|[1-2][0-9]|3[0-7])\.ffn_.*=CPU'
```

### 37 CPU FFNs

Blocks `0-36`:

```bash
--override-tensor 'blk\.([0-9]|[1-2][0-9]|3[0-6])\.ffn_.*=CPU'
```

### 36 CPU FFNs

Blocks `0-35`:

```bash
--override-tensor 'blk\.([0-9]|[1-2][0-9]|3[0-5])\.ffn_.*=CPU'
```

The general tuning strategy is:

```text
1. Start with a configuration known to fit.
2. Move one FFN back to the GPU.
3. Restart llama.cpp.
4. Verify that the model and MTP context both initialize.
5. Benchmark generation speed.
6. Repeat until VRAM allocation fails.
7. Return to the fastest stable configuration.
```

Do not optimize only for maximum VRAM utilization.

A configuration that technically initializes but leaves almost no VRAM headroom may become unstable or fail when context usage increases.

---

# CPU thread tuning

This configuration currently uses:

```bash
--threads 14
```

Hybrid inference is sensitive to CPU thread count because the offloaded FFNs execute on the CPU.

More threads do not automatically mean more tokens per second.

Useful values to benchmark on high-core-count CPUs include:

```text
14
16
20
24
```

Benchmark each configuration rather than assuming the maximum thread count will be fastest.

Memory bandwidth can become the limiting factor before CPU compute capacity does.

---

# Benchmarking

Do not benchmark generation speed using only a one-token or extremely short answer.

A more meaningful benchmark should generate at least several hundred tokens.

For example:

```text
Explain how a modern compiler works from lexical analysis through machine
code generation. Write at least 1,500 words and explain each major stage
in detail.
```

Then inspect the final llama.cpp timing output.

Example:

```text
Prompt:      XX.X t/s
Generation:  XX.X t/s
```

The most important number for interactive use is generally:

```text
Generation
```

Also remember that generation performance can change as the active context becomes larger.

A model producing:

```text
16 t/s @ ~0K active context
```

is not guaranteed to maintain the same speed at:

```text
64K active context
128K active context
```

For reproducible comparisons, benchmark at similar context occupancy.

---

# Current result

Current working configuration:

| Parameter     | Value                |
| ------------- | -------------------- |
| Model         | Qwen3.8-27B          |
| Quantization  | AD-Q5_K-Q4_K         |
| Model type    | Dense 27B            |
| GPU           | RTX 4090 Laptop      |
| VRAM          | 16 GB                |
| CPU           | Core i9-14900HX      |
| RAM           | 64 GB DDR5-5600      |
| Backend       | Vulkan               |
| Context       | 131,072              |
| KV cache      | Q4_0 / Q4_0          |
| FFNs on CPU   | 39                   |
| Batch         | 512                  |
| UBatch        | 512                  |
| Threads       | 14                   |
| MTP draft max | 4                    |
| Generation    | **~16 t/s observed** |

The configuration is still being tuned.

The next optimization targets are:

```text
- Reduce the number of CPU FFNs
- Find the optimal CPU thread count
- Measure sustained speed at larger active contexts
- Measure MTP acceptance rate
- Compare MTP draft depths
```

---

# Why not just use a smaller quant?

An IQ4 or Q4 model can fit substantially more weights on the GPU and will generally be easier to run on a 16 GB card.

The purpose of this configuration is different:

> **Keep Q5-level model quality while retaining a very large context window and usable interactive generation speed on consumer 16 GB hardware.**

The current result demonstrates that running a dense 27B Q5 model at approximately **16 tokens/s with a 131K context allocation** is possible with carefully tuned CPU/GPU tensor placement.

---

# Requirements

You need a recent build of:

* `llama.cpp`
* Vulkan support
* Qwen3.8 model support
* MTP support
* `--override-tensor` support

Check your build with:

```bash
llama-cli --version
```

The configuration was developed using a recent `llama.cpp` build in the `b103xx` generation.

Behavior and command-line options may change in future versions.

---

# Notes

This is not intended to be a universal optimal configuration.

The ideal FFN split depends on:

* GPU VRAM
* system RAM bandwidth
* CPU architecture
* GPU backend
* quantization
* context size
* KV cache format
* MTP configuration
* llama.cpp version

The provided settings should therefore be treated as a **known working starting point for 16 GB hybrid inference**, not as a fixed rule for every system.

---

# License

This repository contains configuration and launch scripts only.

The Qwen model, GGUF quantization, and `llama.cpp` are distributed under their respective licenses.
