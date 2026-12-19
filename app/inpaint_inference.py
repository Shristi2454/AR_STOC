import os
from typing import Optional

from PIL import Image

from diffusers import StableDiffusionInpaintPipeline

try:
    from .tryon_common import (
        INPAINT_MODEL_ID,
        NEGATIVE_PROMPT,
        attach_ip_adapter,
        composite_on_original,
        device_and_dtype,
        garment_prompt_image,
        load_image_encoder,
        person_garment_mask,
        working_size,
    )
except ImportError:
    from tryon_common import (
        INPAINT_MODEL_ID,
        NEGATIVE_PROMPT,
        attach_ip_adapter,
        composite_on_original,
        device_and_dtype,
        garment_prompt_image,
        load_image_encoder,
        person_garment_mask,
        working_size,
    )


# Optional: disable telemetry & xformers warnings
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["XFORMERS_DISABLED"] = "1"


def load_inpaint_model():
    """
    Load SD Inpainting + IP-Adapter on CPU or GPU. Called once for caching.
    """
    device, dtype = device_and_dtype()

    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        INPAINT_MODEL_ID,
        image_encoder=load_image_encoder(dtype),
        safety_checker=None,  # was blacking out some outputs
        requires_safety_checker=False,
        torch_dtype=dtype,
    )
    attach_ip_adapter(pipe)
    return pipe.to(device)


# Cache the model (loaded only once)
PIPE = None


def run_inpaint_tryon(
    person_image: Image.Image,
    cloth_image: Image.Image,
    mask_image: Optional[Image.Image] = None,
    pose_json=None,  # ignored, kept for compatibility
    num_inference_steps: int = 30,
    guidance_scale: float = 7.0,
    garment_scale: float = 0.8,
    include_arms: bool = True,
    prompt: str = "a realistic photo of a person wearing the garment, high quality",
    seed: Optional[int] = None,
) -> Image.Image:
    """
    Virtual try-on without pose control.

    The garment conditions generation through IP-Adapter; the repaint mask is
    the person's current top (+ arms unless `include_arms=False`, which suits
    short-sleeved garments) from clothes segmentation. `mask_image`,
    if given, must be in person-image space (white = repaint), not the
    dataset's cloth-mask.
    """
    import torch

    global PIPE
    if PIPE is None:
        PIPE = load_inpaint_model()

    person_image = person_image.convert("RGB")
    cloth_image = cloth_image.convert("RGB")

    if mask_image is None:
        mask_image = person_garment_mask(person_image, include_arms=include_arms)
    mask_image = mask_image.convert("L").resize(person_image.size, Image.NEAREST)

    w, h = working_size(person_image.size)
    person_small = person_image.resize((w, h), Image.LANCZOS)
    mask_small = mask_image.resize((w, h), Image.NEAREST)

    PIPE.set_ip_adapter_scale(garment_scale)
    generator = None if seed is None else torch.Generator("cpu").manual_seed(seed)

    result = PIPE(
        prompt=prompt,
        negative_prompt=NEGATIVE_PROMPT,
        image=person_small,
        mask_image=mask_small,
        ip_adapter_image=garment_prompt_image(cloth_image),
        height=h,
        width=w,
        guidance_scale=guidance_scale,
        num_inference_steps=num_inference_steps,
        generator=generator,
    ).images[0]

    return composite_on_original(person_image, result, mask_image)

