import os
from typing import Optional

from PIL import Image

from diffusers import (
    ControlNetModel,
    StableDiffusionControlNetInpaintPipeline,
)
from controlnet_aux import OpenposeDetector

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


# -----------------------------
# Environment tweaks
# -----------------------------
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["XFORMERS_DISABLED"] = os.environ.get("XFORMERS_DISABLED", "1")


# -----------------------------
# Lazy-loaded globals
# -----------------------------
CONTROLNET_PIPE: Optional[StableDiffusionControlNetInpaintPipeline] = None
OPENPOSE_DETECTOR: Optional[OpenposeDetector] = None


def _load_models():
    """
    Load ControlNet (OpenPose) + SD Inpaint + IP-Adapter, once.
    """
    global CONTROLNET_PIPE, OPENPOSE_DETECTOR

    if CONTROLNET_PIPE is not None and OPENPOSE_DETECTOR is not None:
        return

    device, dtype = device_and_dtype()
    print(f"[ControlNet] Loading models on {device} with dtype={dtype}...")

    # 1) OpenPose ControlNet: keeps the body pose
    controlnet = ControlNetModel.from_pretrained(
        "lllyasviel/sd-controlnet-openpose",
        torch_dtype=dtype,
    )

    # 2) SD Inpaint + ControlNet. Safety checker off for research use
    #    (it was blacking out some outputs).
    pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
        INPAINT_MODEL_ID,
        controlnet=controlnet,
        image_encoder=load_image_encoder(dtype),
        safety_checker=None,
        requires_safety_checker=False,
        torch_dtype=dtype,
    )

    # 3) IP-Adapter: feeds the garment image to the model as an image prompt
    attach_ip_adapter(pipe)
    pipe.to(device)

    # 4) OpenPose detector (person image -> pose map)
    OPENPOSE_DETECTOR = OpenposeDetector.from_pretrained("lllyasviel/ControlNet")
    CONTROLNET_PIPE = pipe

    print("[ControlNet] Models loaded.")


# -----------------------------
# Main try-on function
# -----------------------------
def run_controlnet_tryon(
    person_image: Image.Image,
    cloth_image: Image.Image,
    mask_image: Optional[Image.Image] = None,
    pose_json: Optional[str] = None,  # not used; pose comes from OpenPose
    num_inference_steps: int = 30,
    guidance_scale: float = 7.0,
    controlnet_conditioning_scale: float = 1.3,
    garment_scale: float = 0.8,
    include_arms: bool = True,
    prompt: str = "a realistic photo of a person wearing the garment, high quality",
    seed: Optional[int] = None,
) -> Image.Image:
    """
    Pose-aware virtual try-on.

      - The garment image conditions generation through IP-Adapter
        (`garment_scale`: 0 = ignore garment, ~1 = follow it closely).
      - The repaint mask is the person's current top (+ arms), found by
        clothes segmentation; `mask_image` (person-space, white = repaint)
        overrides it.
      - `include_arms`: set False for short-sleeved garments so the arms
        stay as they are and the model can't invent long sleeves.
      - OpenPose ControlNet keeps the body pose
        (`controlnet_conditioning_scale` > 1 holds it more firmly).
      - Everything outside the mask is copied from the input photo.
    """
    import torch

    _load_models()
    pipe = CONTROLNET_PIPE
    openpose = OPENPOSE_DETECTOR

    person_image = person_image.convert("RGB")
    cloth_image = cloth_image.convert("RGB")

    # 1) Where to draw the garment: on the person's body
    if mask_image is None:
        mask_image = person_garment_mask(person_image, include_arms=include_arms)
    mask_image = mask_image.convert("L").resize(person_image.size, Image.NEAREST)

    # 2) Work at the photo's aspect ratio instead of a squashed 512x512
    w, h = working_size(person_image.size)
    person_small = person_image.resize((w, h), Image.LANCZOS)
    mask_small = mask_image.resize((w, h), Image.NEAREST)

    # 3) Pose map
    pose_image = openpose(person_small).resize((w, h))

    # 4) Generate
    pipe.set_ip_adapter_scale(garment_scale)
    generator = None if seed is None else torch.Generator("cpu").manual_seed(seed)

    result = pipe(
        prompt=prompt,
        negative_prompt=NEGATIVE_PROMPT,
        image=person_small,
        mask_image=mask_small,
        control_image=pose_image,
        ip_adapter_image=garment_prompt_image(cloth_image),
        height=h,
        width=w,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        controlnet_conditioning_scale=controlnet_conditioning_scale,
        generator=generator,
    ).images[0]

    # 5) Keep everything outside the garment region pixel-identical
    return composite_on_original(person_image, result, mask_image)
