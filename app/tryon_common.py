"""
Shared helpers for both try-on paths (ControlNet and plain inpaint).

The garment reaches the diffusion model through IP-Adapter (an image prompt),
and the region to repaint comes from segmenting the *person's* current top,
not from the cloth photo.
"""
from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageChops, ImageDraw, ImageFilter

INPAINT_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-inpainting"

# IP-Adapter Plus keeps more garment detail (patterns, logos) than the base one.
IP_ADAPTER_REPO = "h94/IP-Adapter"
IP_ADAPTER_SUBFOLDER = "models"
IP_ADAPTER_WEIGHTS = "ip-adapter-plus_sd15.bin"
IP_ADAPTER_IMAGE_ENCODER = "models/image_encoder"

# Human parsing model with "Upper-clothes", "Dress", "Left-arm", ... labels.
CLOTHES_SEG_MODEL_ID = "mattmdjaga/segformer_b2_clothes"
GARMENT_LABELS = ("Upper-clothes", "Dress", "Scarf")
ARM_LABELS = ("Left-arm", "Right-arm")
# Never repainted, even after the mask is grown: keeps the waistband, face, etc. intact.
PROTECTED_LABELS = ("Skirt", "Pants", "Belt", "Face", "Hair", "Sunglasses", "Hat")

NEGATIVE_PROMPT = (
    "deformed, distorted, disfigured, extra limbs, blurry, low quality, "
    "bad anatomy, text, watermark"
)


def device_and_dtype() -> Tuple[str, torch.dtype]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    return device, dtype


def load_image_encoder(dtype: torch.dtype):
    """CLIP image encoder that IP-Adapter Plus SD1.5 expects."""
    from transformers import CLIPVisionModelWithProjection

    return CLIPVisionModelWithProjection.from_pretrained(
        IP_ADAPTER_REPO, subfolder=IP_ADAPTER_IMAGE_ENCODER, torch_dtype=dtype
    )


def attach_ip_adapter(pipe) -> None:
    pipe.load_ip_adapter(
        IP_ADAPTER_REPO, subfolder=IP_ADAPTER_SUBFOLDER, weight_name=IP_ADAPTER_WEIGHTS
    )


# -----------------------------
# Sizing
# -----------------------------
def working_size(size: Tuple[int, int], base: int = 512, max_side: int = 768) -> Tuple[int, int]:
    """
    Keep the photo's aspect ratio: short side ~= base, long side <= max_side,
    both multiples of 8 (required by the VAE).
    """
    w, h = size
    scale = min(base / min(w, h), max_side / max(w, h))
    return max(8, int(w * scale) // 8 * 8), max(8, int(h * scale) // 8 * 8)


def garment_prompt_image(cloth_image: Image.Image) -> Image.Image:
    """
    Pad the garment to a square on white. CLIP's processor centre-crops to a
    square, which would otherwise cut off the top/bottom of a tall product shot.
    """
    cloth_image = cloth_image.convert("RGB")
    w, h = cloth_image.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (255, 255, 255))
    canvas.paste(cloth_image, ((side - w) // 2, (side - h) // 2))
    return canvas


# -----------------------------
# Person-space garment mask
# -----------------------------
_SEG_PROCESSOR = None
_SEG_MODEL = None


def _load_segmenter():
    global _SEG_PROCESSOR, _SEG_MODEL
    if _SEG_MODEL is None:
        from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation

        _SEG_PROCESSOR = SegformerImageProcessor.from_pretrained(CLOTHES_SEG_MODEL_ID)
        _SEG_MODEL = SegformerForSemanticSegmentation.from_pretrained(CLOTHES_SEG_MODEL_ID)
        _SEG_MODEL.eval()
    return _SEG_PROCESSOR, _SEG_MODEL


def _fallback_torso_mask(size: Tuple[int, int]) -> Image.Image:
    w, h = size
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rectangle(
        (int(0.20 * w), int(0.20 * h), int(0.80 * w), int(0.80 * h)), fill=255
    )
    return mask


def person_garment_mask(
    person_image: Image.Image,
    include_arms: bool = True,
    dilate_px: Optional[int] = None,
) -> Image.Image:
    """
    Mask (255 = repaint) covering the top the person is wearing now, so the
    new garment is drawn where their body actually is. Arms are included by
    default so sleeve length can change. The mask is grown slightly, but never
    over PROTECTED_LABELS (or the arms when they are excluded). Falls back to
    a torso box if no clothing is found.
    """
    processor, model = _load_segmenter()
    w, h = person_image.size

    inputs = processor(images=person_image.convert("RGB"), return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    logits = torch.nn.functional.interpolate(
        logits, size=(h, w), mode="bilinear", align_corners=False
    )
    labels = logits.argmax(dim=1)[0].cpu().numpy()

    name_to_id = {name: int(i) for i, name in model.config.id2label.items()}

    def ids_for(names):
        return [name_to_id[n] for n in names if n in name_to_id]

    wanted = GARMENT_LABELS + (ARM_LABELS if include_arms else ())
    protected = PROTECTED_LABELS + (() if include_arms else ARM_LABELS)

    region = np.isin(labels, ids_for(wanted))
    keep = np.isin(labels, ids_for(protected))
    if region.sum() < 0.01 * w * h:
        return _fallback_torso_mask((w, h))

    mask = Image.fromarray((region * 255).astype(np.uint8), mode="L")
    # Grow the mask a little so the new garment can be looser than the old one...
    if dilate_px is None:
        dilate_px = max(3, int(0.02 * max(w, h)))
    grown = np.array(mask.filter(ImageFilter.MaxFilter(dilate_px * 2 + 1))) > 0
    # ...but only into background, never into the skirt/trousers, face, hair, etc.
    grown &= ~keep
    return Image.fromarray((grown * 255).astype(np.uint8), mode="L")


# -----------------------------
# Compositing
# -----------------------------
def composite_on_original(
    original: Image.Image, generated: Image.Image, mask: Image.Image
) -> Image.Image:
    """
    Paste the generated pixels back only inside the (feathered) mask, so the
    face, hair and background stay exactly as in the input photo.
    """
    generated = generated.resize(original.size, Image.LANCZOS)
    mask = mask.resize(original.size, Image.NEAREST)
    feather = max(2, int(0.006 * max(original.size)))
    # Feather only inward, so nothing outside the mask (e.g. the skirt) changes.
    soft = ImageChops.darker(mask.filter(ImageFilter.GaussianBlur(feather)), mask)
    return Image.composite(generated, original.convert("RGB"), soft)
