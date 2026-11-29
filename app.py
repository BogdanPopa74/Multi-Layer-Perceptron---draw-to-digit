import numpy as np
import streamlit as st
from PIL import Image
from src.mlp import MLP
from streamlit_drawable_canvas import st_canvas


@st.cache_resource
def incarca_model():
    model = MLP()
    model.load("models/mlp.npz")
    return model


model = incarca_model()

st.title("Recunoaștere de cifre")
st.write("Desenează o cifră mare, pe mijlocul pânzei.")

coloana_stanga, coloana_dreapta = st.columns(2)

with coloana_stanga:
    canvas = st_canvas(
        width=280,
        height=280,
        stroke_color="#ffffff",
        background_color="#000000",
        stroke_width=20,
        drawing_mode="freedraw",
        return_image_data=True,
        key="canvas_meu",
    )

if canvas.image_data is not None:
    img_gray = canvas.image_data[:, :, 0].astype(np.uint8)
    img_resized = Image.fromarray(img_gray).resize((28, 28))
    matrice_2d = np.array(img_resized) / 255.0
    matrix_draw = matrice_2d.reshape(1, 784)
    if matrix_draw.max() > 0:
        probabilitati = model.predict_proba(matrix_draw)[0]
        cifra = np.argmax(probabilitati)

        with coloana_dreapta:
            st.metric("Rețeaua zice", int(cifra))
            st.write(f"Sigură: {probabilitati[cifra] * 100:.0f}%")
            st.image(img_resized, caption="Ce vede rețeaua (28×28)", width=140)

        st.subheader("Probabilități pentru fiecare cifră")
        st.bar_chart(probabilitati)
