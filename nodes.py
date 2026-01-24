import torch
import comfy.utils
from comfy.model_management import throw_exception_if_processing_interrupted
import gc


class TemporalVAEDecode:
    """
    Universal Smart VAE Decode (GPT v2)

    ✔ Sliding window with temporal overlap
    ✔ Correct frame count (no drops)
    ✔ VRAM-safe batching
    ✔ Robust output normalization
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "vae": ("VAE",),
                "frames_per_batch": ("INT", {
                    "default": 8,
                    "min": 1,
                    "max": 128,
                    "step": 1
                }),
                "overlap": ("INT", {
                    "default": 2,
                    "min": 0,
                    "max": 16,
                    "step": 1
                }),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "latent/video"

    # ------------------------------------------------------------

    def decode(self, samples, vae, frames_per_batch, overlap):
        latents = samples["samples"]

        # ---- Image path ----
        if latents.dim() == 4:
            with torch.no_grad():
                img = vae.decode(latents)
            return (self._normalize(img),)

        # ---- Video path ----
        B, C, F, H, W = latents.shape

        # time scale (official if possible)
        if hasattr(vae, "downscale_index_formula") and vae.downscale_index_formula:
            time_scale = vae.downscale_index_formula[0]
        else:
            time_scale = 1  # safe fallback

        overlap = min(overlap, frames_per_batch - 1)

        output_chunks = []
        h_ref = w_ref = None

        pbar = comfy.utils.ProgressBar(F)

        for start in range(0, F, frames_per_batch):
            throw_exception_if_processing_interrupted()

            end = min(start + frames_per_batch, F)

            ctx_start = max(0, start - overlap)
            ctx_end = min(F, end + overlap)

            latent_chunk = latents[:, :, ctx_start:ctx_end, :, :]

            with torch.no_grad():
                decoded_raw = vae.decode(latent_chunk)

            decoded = self._normalize(decoded_raw)

            # ---- trim temporal context ----
            front_trim = (start - ctx_start) * time_scale

            if end == F:
                valid = decoded[front_trim:]
            else:
                core_len = (end - start) * time_scale
                valid = decoded[front_trim: front_trim + core_len]

            # ---- spatial alignment ----
            if h_ref is None:
                h_ref, w_ref = valid.shape[1:3]
            else:
                valid = self._center_crop(valid, h_ref, w_ref)

            output_chunks.append(valid)

            # cleanup
            del latent_chunk, decoded_raw, decoded, valid
            gc.collect()
            torch.cuda.empty_cache()

            pbar.update(end - start)

        final = torch.cat(output_chunks, dim=0)
        print(f"✅ Final frames: {final.shape[0]}")

        return (final,)

    # ------------------------------------------------------------

    def _normalize(self, tensor):
        if isinstance(tensor, (list, tuple)):
            tensor = tensor[0]

        # [B, C, F, H, W]
        if tensor.dim() == 5 and tensor.shape[1] in (3, 4):
            tensor = tensor[0].permute(1, 2, 3, 0)

        # [B, F, H, W, C]
        elif tensor.dim() == 5 and tensor.shape[-1] in (3, 4):
            tensor = tensor[0]

        # [B, C, H, W]
        elif tensor.dim() == 4 and tensor.shape[1] in (3, 4):
            tensor = tensor.permute(0, 2, 3, 1)

        # already [F, H, W, C]
        elif tensor.dim() == 4:
            pass
        else:
            raise RuntimeError(f"Unsupported VAE output shape: {tensor.shape}")

        tensor = torch.clamp(tensor, 0.0, 1.0)
        if tensor.shape[-1] > 3:
            tensor = tensor[..., :3]

        return tensor.contiguous()

    # ------------------------------------------------------------

    def _center_crop(self, tensor, h_ref, w_ref):
        _, h, w, _ = tensor.shape
        if h == h_ref and w == w_ref:
            return tensor

        y0 = max(0, (h - h_ref) // 2)
        x0 = max(0, (w - w_ref) // 2)
        return tensor[:, y0:y0 + h_ref, x0:x0 + w_ref, :]


# ------------------------------------------------------------

NODE_CLASS_MAPPINGS = {
    "TemporalVAEDecode": TemporalVAEDecode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TemporalVAEDecode": "Temporal VAE Decode (No Frame Loss)"
}
