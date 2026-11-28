import numpy as np
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

st.write("Draw a digit below and click 'Predict' to see the model's prediction.")
canvas = st_canvas(
    width=280,
    height=280,
    stroke_color="#ffffff",
    background_color="#000000",
    stroke_width=20,
    drawing_mode="freedraw",
    key="canvas_meu",
    update_streamlit=True,
    return_image_data=True,
)
if canvas.image_data is not None:
    img_gray = canvas.image_data[:, :, 0]
    img_resized = Image.fromarray(img_gray).resize((28, 28))
    matrice_2d = np.array(img_resized) / 255.0
    matrix_draw = matrice_2d.reshape(1, 784)
    st.write("Forma finala a lui matrix_draw:28x28")
    st.image(matrix_draw.reshape(28, 28), width=140)
