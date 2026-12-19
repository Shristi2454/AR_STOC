import streamlit as st
from PIL import Image

# Correct import path
from app.controlnet_inference import run_controlnet_tryon


#config
st.set_page_config(
    page_title="AR Virtual Try-On",
    layout="wide"
)

st.title("AR Virtual Try-On System")


#person image upload
st.subheader("Upload Person Image")

person_file = st.file_uploader(
    "Select a person image (JPG/PNG)",
    type=["jpg", "jpeg", "png"]
)

if person_file:
    person_img = Image.open(person_file).convert("RGB")
    st.image(person_img, caption="Person Image", width=300)
else:
    person_img = None


#cloth image upload
st.subheader("Upload Clothing Image")

cloth_file = st.file_uploader(
    "Select a clothing image (JPG/PNG)",
    type=["jpg", "jpeg", "png"]
)

if cloth_file:
    cloth_img = Image.open(cloth_file).convert("RGB")
    st.image(cloth_img, caption="Cloth Image", width=300)
else:
    cloth_img = None


#inference
st.subheader("Inference Settings")

col1, col2, col3 = st.columns(3)

with col1:
    num_steps = st.slider("Inference Steps", 10, 75, 30)

with col2:
    guidance = st.slider("Guidance Scale", 1.0, 12.0, 7.5)

with col3:
    garment_scale = st.slider(
        "Garment strength", 0.0, 1.2, 0.8, 0.05,
        help="How closely the result follows the uploaded clothing image.",
    )

col4, col5 = st.columns(2)

with col4:
    pose_scale = st.slider(
        "Pose strength", 0.5, 2.0, 1.3, 0.1,
        help="How firmly the person's original pose is kept.",
    )

with col5:
    long_sleeves = st.checkbox(
        "Garment has long sleeves", value=False,
        help="Unticked: arms are left as they are (best for t-shirts / tank tops). "
             "Ticked: arms are repainted so long sleeves can be drawn.",
    )

prompt = st.text_input(
    "Prompt",
    "a realistic virtual try-on of the person wearing the garment"
)



run_btn = st.button(" Run Virtual Try-On")


# Execute inference on button click
if run_btn:
    if not (person_img and cloth_img):
        st.error("Please upload BOTH a person image and a cloth image.")
    else:
        with st.spinner("Generating try-on result... please wait ⏳"):
            try:
                output = run_controlnet_tryon(
                person_image=person_img,
                cloth_image=cloth_img,
                mask_image=None,  # auto: segment the person's current top
                pose_json=None,
                num_inference_steps=num_steps,
                guidance_scale=guidance,
                garment_scale=garment_scale,
                controlnet_conditioning_scale=pose_scale,
                include_arms=long_sleeves,
                prompt=prompt,
            )

                st.success("Done!")
                st.image(output, caption="Virtual Try-On Result", use_column_width=True)

            except Exception as e:
                st.error(f" Inference failed: {e}")
