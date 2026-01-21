# ComfyUI-UniversalSmartVAE
VRAM-safe VAE decoder for video latents in ComfyUI. Decodes 5D video latents in temporal batches to prevent GPU memory explosions.
# 🎬 UniversalSmartVAEDecode for ComfyUI

**UniversalSmartVAEDecode** is a VRAM-safe VAE decoder node for **video latents** in ComfyUI.

It solves a common problem when working with long video sequences (especially LTX-2):
decoding all frames at once often causes **VRAM explosions or crashes**.

This node decodes video latents **in temporal batches**, keeping GPU memory usage under control.

---

## ✨ Features

- ✅ Supports **5D video latents** `[B, C, F, H, W]`
- ✅ Temporal batching (`frames_per_batch`)
- ✅ Compatible with **LTX-2** and standard ComfyUI VAEs
- ✅ No spatial tiling, no heuristics, no guessing
- ✅ Clean VRAM release between batches
- ✅ Simple, maintainable, production-safe code

---

## 🚫 What this node does NOT do

This is a **deliberately conservative design**.

- ❌ No spatial tiling
- ❌ No scale-factor guessing
- ❌ No format “auto-magic”
- ❌ No experimental blending logic

If your workflow needs spatial tiling, that should be handled **before or after decoding**, not inside VAE decode.

---

## 🧠 Why this node exists

Standard ComfyUI VAE decoding often fails with:

- Long video sequences
- High resolutions
- LTX-style video latents
- Limited VRAM

Instead of decoding the full video at once, this node decodes **small frame batches**, dramatically reducing peak VRAM usage.

---

## 📥 Installation

Clone into your ComfyUI `custom_nodes` directory:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/uczensokratesa/ComfyUI-UniversalSmartVAE.git
