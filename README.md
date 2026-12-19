# AR_STOC: Smart Try-On for Clothes

AR_STOC is a virtual try-on system. Give it a photo of a person and a photo of a garment, and it generates a new photo of that person wearing the garment. It keeps their face, hair, pose, background and lower-body clothing unchanged.

It is built on Stable Diffusion inpainting, with the garment supplied as an image prompt (IP-Adapter) and the body pose held by an OpenPose ControlNet. You can use it interactively through a Streamlit web app, or run it over a dataset as a batch job with a ClearML pipeline.

> **Status:** research prototype. It works on still photos, not live camera video, and it is slow on a CPU (about 12 minutes per image). See [Limitations](#limitations).

## Example

| Person | Garment | Result |
|---|---|---|
| ![person](docs/example_person.jpg) | ![garment](docs/example_garment.png) | ![result](docs/example_result.png) |

The new top takes the stripes and short sleeves from the garment image. The face, hair, arms, background and skirt are copied pixel-for-pixel from the original photo.

## How it works

```
person photo ──► clothes segmentation ──► mask of the current top (+ arms, optional)
      │                                         │
      ├──► OpenPose ──► pose map ───────────────┤
      │                                         ▼
garment photo ──► IP-Adapter (image prompt) ──► SD inpainting + ControlNet
                                                │
                                                ▼
                         paste result back onto the original photo, inside the mask only
```

1. **Find where the garment goes.** The segmentation model [`mattmdjaga/segformer_b2_clothes`](https://huggingface.co/mattmdjaga/segformer_b2_clothes) labels the person's current top. The mask grows slightly so the new garment can be looser than the old one, but it never covers the skirt or trousers, face, hair or accessories. For short-sleeved garments the arms are also left alone. If no clothing is found, a torso box is used instead.
2. **Keep the pose.** [`lllyasviel/sd-controlnet-openpose`](https://huggingface.co/lllyasviel/sd-controlnet-openpose) gets a skeleton from the person photo, so the new garment follows the same body position.
3. **Show the model the garment.** The garment photo is padded to a square and passed through [IP-Adapter Plus](https://huggingface.co/h94/IP-Adapter) (`ip-adapter-plus_sd15.bin`). This gives the model the garment's colour, pattern and style.
4. **Generate.** [`stable-diffusion-v1-5/stable-diffusion-inpainting`](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting) repaints only the masked region, at the photo's own aspect ratio rather than a squashed 512×512.
5. **Composite.** The result is pasted back onto the original photo inside the mask, with edges softened inward only, so every other pixel stays identical to the input.

## Project structure

```
app/
  app_streamlit.py         Streamlit web UI (uses the ControlNet path)
  controlnet_inference.py  Try-on with pose control: ControlNet + inpaint + IP-Adapter
  inpaint_inference.py     Try-on without pose control: inpaint + IP-Adapter (used by the pipeline)
  tryon_common.py          Shared code: garment mask, sizing, IP-Adapter loading, compositing
  pipeline_decorator.py    ClearML pipeline: preprocessing -> batch try-on -> evaluation
  run_inpaint_pipeline.py  Entry point that launches the ClearML pipeline
  data_prep.py, dataset.py Early dataset helpers (not used by the current pipeline)
pipeline_outputs/          Sample outputs from earlier runs
train_pairs.txt            Person/cloth pairs ("<person>.jpg <cloth>.jpg"), VITON-HD style
requirements.txt           Pinned pip dependencies (CPU PyTorch)
pyproject.toml, poetry.lock  The same pins for Poetry
```

## Setup

Requires **Python 3.9**. The first run downloads about 7 GB of models from Hugging Face.

With pip:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Or with Poetry:

```bash
poetry install
```

The pins install the **CPU** build of PyTorch. If you have an NVIDIA GPU, install a CUDA build of `torch==2.2.0` and `torchvision==0.17.0` instead. The code uses the GPU automatically, in float16, when one is available.

## Usage

### Web app

From the project root:

```bash
python -m streamlit run app/app_streamlit.py
```

Use `python -m streamlit` instead of plain `streamlit`, so that the `app` package can be imported.

Upload a person photo and a garment photo, then adjust:

| Control | Effect |
|---|---|
| Inference Steps | More steps: more detail, slower (default 30) |
| Guidance Scale | How strongly the text prompt is followed |
| Garment strength | How closely the result follows the garment image (0 = ignore it, about 1 = follow closely) |
| Pose strength | How firmly the original pose is kept |
| Garment has long sleeves | Ticked: the arms are repainted so long sleeves can be drawn. Unticked: the arms are kept as they are |

### From Python

```python
from PIL import Image
from app.controlnet_inference import run_controlnet_tryon

result = run_controlnet_tryon(
    person_image=Image.open("person.jpg"),
    cloth_image=Image.open("garment.jpg"),
    garment_scale=0.8,                  # IP-Adapter strength
    controlnet_conditioning_scale=1.3,  # pose strength
    include_arms=False,                 # False for short-sleeved garments
    num_inference_steps=25,
    seed=42,                            # repeatable results
)
result.save("result.png")
```

`run_inpaint_tryon` in `app/inpaint_inference.py` takes the same garment and mask arguments but has no pose control. You can pass your own `mask_image`: it must be drawn on the person photo, with white marking the area to repaint.

### Batch pipeline (ClearML)

`app/pipeline_decorator.py` defines a three-step [ClearML](https://clear.ml/) pipeline:

1. **Preprocessing.** Downloads a ClearML Dataset that contains `image/`, `cloth/` and `train_pairs.txt`, then optionally samples a fraction of the pairs (2% by default).
2. **Try-on inference.** Runs `run_inpaint_tryon` on each pair and logs every result image.
3. **Evaluation.** Records simple per-image pixel statistics.

```bash
python -m app.run_inpaint_pipeline
```

This needs a configured ClearML server (`clearml-init`), a dataset ID (set in `run_inpaint_pipeline.py`), and an agent listening on the `ar_stoc` queue.

## Limitations

- **Not real-time AR.** The system works on still photos. There is no camera feed or live overlay yet.
- **Speed.** About 12 minutes per 512×680 image on a CPU. A GPU is needed for anything interactive.
- **Garment fidelity.** IP-Adapter carries colour, pattern and overall style well, but not exact shape, logos or text. Fine details such as stripes may bend. Dedicated try-on models (for example IDM-VTON or OOTDiffusion) reproduce garments more exactly.
- **Tops only.** The mask targets upper-body garments (tops, dresses, scarves).
- **Evaluation.** The pipeline's pixel statistics are not a quality measure. SSIM, LPIPS or FID against ground truth would be needed for that.
- **Safety checker disabled.** The Stable Diffusion safety checker is turned off for research use, because it was blacking out ordinary outputs.

## Models and licences

All models are downloaded from Hugging Face and remain under their own licences: Stable Diffusion v1.5 inpainting (CreativeML OpenRAIL-M), ControlNet OpenPose, IP-Adapter, and SegFormer clothes segmentation. Check each model card before any non-research use.

## Licence

MIT (see `pyproject.toml`).
