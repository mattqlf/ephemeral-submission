"""Real-ESRGAN x2 neural upscaler for post-VAE frame enhancement.

Usage:
    from utils.upscaler import download_weights, load_upscaler, upscale_frames

    weights_path = download_weights("/path/to/models")
    model = load_upscaler(weights_path, device=torch.device("cuda:0"), compile=True)
    upscaled = upscale_frames(model, vae_output)  # [B, T, C, H, W] -> [B, T, C, 2H, 2W]
"""

import os
import logging

import torch

logger = logging.getLogger("ephemeral.upscaler")

HF_REPO = "ai-forever/Real-ESRGAN"
HF_FILENAME = "RealESRGAN_x2.pth"


def download_weights(model_dir: str) -> str:
    """Download Real-ESRGAN x2 weights if not already present.

    Returns the path to the weights file.
    """
    dest_dir = os.path.join(model_dir, "upscaler")
    dest_path = os.path.join(dest_dir, HF_FILENAME)

    if os.path.exists(dest_path):
        logger.info("Upscaler weights already exist: %s", dest_path)
        return dest_path

    from huggingface_hub import hf_hub_download

    logger.info("Downloading upscaler weights from %s/%s...", HF_REPO, HF_FILENAME)
    downloaded = hf_hub_download(
        repo_id=HF_REPO,
        filename=HF_FILENAME,
        local_dir=dest_dir,
    )
    logger.info("Upscaler weights downloaded: %s", downloaded)
    return downloaded


def load_upscaler(
    weights_path: str,
    device: torch.device,
    compile: bool = True,
    compile_mode: str = "max-autotune-no-cudagraphs",
):
    """Load the Real-ESRGAN x2 model via spandrel.

    Returns the loaded model on the specified device.
    """
    import spandrel

    logger.info("Loading upscaler from %s onto %s", weights_path, device)
    model = spandrel.ModelLoader().load_from_file(weights_path)
    model = model.to(device, dtype=torch.float16)
    model.eval()

    if compile:
        logger.info("Compiling upscaler (mode=%s)...", compile_mode)
        model.model = torch.compile(model.model, mode=compile_mode)
        logger.info("Upscaler compiled")

    return model


def upscale_frames(model, video: torch.Tensor) -> torch.Tensor:
    """Upscale VAE-decoded video frames 2x.

    Args:
        model: spandrel model returned by load_upscaler
        video: tensor of shape [B, T, C, H, W] in range [-1, 1]

    Returns:
        Upscaled tensor [B, T, C, 2H, 2W] in range [-1, 1]
    """
    B, T, C, H, W = video.shape

    # Reshape to batch dim: [B*T, C, H, W]
    frames = video.reshape(B * T, C, H, W)

    # Convert from [-1, 1] to [0, 1] fp16
    frames = (frames.float() * 0.5 + 0.5).clamp(0, 1).half()

    # Run upscaler
    with torch.no_grad():
        upscaled = model(frames)

    # Convert back from [0, 1] to [-1, 1]
    upscaled = (upscaled.float() * 2 - 1)

    # Reshape back: [B, T, C, 2H, 2W]
    _, C_out, H_out, W_out = upscaled.shape
    upscaled = upscaled.reshape(B, T, C_out, H_out, W_out)

    return upscaled
