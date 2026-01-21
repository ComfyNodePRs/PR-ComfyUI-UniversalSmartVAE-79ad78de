import torch
import comfy.utils
from comfy.model_management import throw_exception_if_processing_interrupted


class UniversalSmartVAEDecode:
    """
    VRAM-safe VAE decoder for VIDEO LATENTS (5D).

    Decodes video latents in temporal batches to avoid VRAM explosions.
    Designed primarily for LTX-2 but compatible with other 5D VAE formats.

    Latent input shape:
        [B, C, F, H, W]

    Output image shape:
        [F, H, W, 3]
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "vae": ("VAE",),
                "frames_per_batch": (
                    "INT",
                    {
                        "default": 4,
                        "min": 1,
                        "max": 128,
                        "step": 1,
                        "tooltip": "Number of frames decoded at once (temporal batching)."
                    }
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "latent/video"

    # ------------------------------------------------------------
    # Core decode
    # ------------------------------------------------------------

    def decode(self, samples, vae, frames_per_batch):
        latents = samples["samples"]

        if latents.dim() != 5:
            raise ValueError(
                f"UniversalSmartVAEDecode expects 5D video latents "
                f"[B, C, F, H, W], got {latents.shape}"
            )

        # Latent shape
        B, C, F, H, W = latents.shape

        # Defensive clamp
        frames_per_batch = min(frames_per_batch, F)

        decoded_chunks = []
        pbar = comfy.utils.ProgressBar(F)

        for start in range(0, F, frames_per_batch):
            throw_exception_if_processing_interrupted()

            end = min(start + frames_per_batch, F)

            # Slice temporal chunk: [B, C, F_sub, H, W]
            latent_chunk = latents[:, :, start:end, :, :]

            with torch.no_grad():
                decoded = vae.decode(latent_chunk)

            # Normalize to [F, H, W, 3]
            decoded = self._normalize(decoded)

            decoded_chunks.append(decoded)
            pbar.update(end - start)

            # Aggressive cleanup (important for long videos)
            del latent_chunk, decoded
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Concatenate all frames along time axis
        output = torch.cat(decoded_chunks, dim=0)

        return (output,)

    # ------------------------------------------------------------
    # Output normalization
    # ------------------------------------------------------------

    def _normalize(self, tensor):
        """
        Normalize various VAE output layouts to:
            [F, H, W, 3]

        Supported formats:
        - [B, F, H, W, C]  (LTX-2 common)
        - [F, H, W, C]
        - [B, C, H, W]
        - [B, C, F, H, W]
        """

        # Case 1: [B, F, H, W, C]
        if tensor.dim() == 5 and tensor.shape[-1] in (3, 4):
            tensor = tensor[0]

        # Case 2: [F, H, W, C]
        elif tensor.dim() == 4 and tensor.shape[-1] in (3, 4):
            pass

        # Case 3: [B, C, H, W]
        elif tensor.dim() == 4 and tensor.shape[1] in (3, 4):
            tensor = tensor.permute(0, 2, 3, 1)

        # Case 4: [B, C, F, H, W]
        elif tensor.dim() == 5 and tensor.shape[1] in (3, 4):
            tensor = tensor[0].permute(1, 2, 3, 0)

        else:
            raise RuntimeError(
                f"Unsupported VAE output shape {tensor.shape}. "
                "Expected one of: "
                "[B,F,H,W,C], [F,H,W,C], [B,C,H,W], [B,C,F,H,W]."
            )

        # Clamp to valid image range
        tensor = torch.clamp(tensor, 0.0, 1.0)

        # Ensure RGB
        if tensor.shape[-1] > 3:
            tensor = tensor[..., :3]

        return tensor.contiguous()


# ------------------------------------------------------------
# Node registration
# ------------------------------------------------------------

NODE_CLASS_MAPPINGS = {
    "UniversalSmartVAEDecode": UniversalSmartVAEDecode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "UniversalSmartVAEDecode": "🎬 UniversalSmartVAEDecode (Video)"
}

