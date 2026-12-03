import os
import numpy as np
from PIL import Image
import streamlit as st
from streamlit_drawable_canvas import st_canvas
import tensorflow as tf

st.set_page_config(
    page_title="Handwritten Digit Recognizer",
    page_icon="✍️",
    layout="centered",
)

MODEL_PATH = "digit_model.keras"

st.title("✍️ Handwritten Digit Recognizer")
st.write(
    "Draw a single digit (**0–9**) on the canvas and click **Predict Digit** "
    "to see how a convolutional neural network classifies your handwriting."
)


@st.cache_resource
def load_or_train_model():
    if os.path.exists(MODEL_PATH):
        return tf.keras.models.load_model(MODEL_PATH)

    with st.spinner("First-time setup: training the MNIST CNN model (takes ~30–60 seconds)..."):
        (x_train, y_train), _ = tf.keras.datasets.mnist.load_data()
        x_train = x_train.astype("float32") / 255.0

        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(28, 28)),
            tf.keras.layers.Reshape((28, 28, 1)),
            tf.keras.layers.Conv2D(32, kernel_size=3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(pool_size=2),
            tf.keras.layers.Conv2D(64, kernel_size=3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(pool_size=2),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(10, activation="softmax"),
        ])

        model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        model.fit(
            x_train,
            y_train,
            epochs=5,
            batch_size=128,
            validation_split=0.1,
            verbose=0,
        )
        model.save(MODEL_PATH)
        return model


def preprocess_canvas(rgba_image):
    """Convert canvas RGBA drawing into a centered 28x28 MNIST-style tensor."""
    rgba = np.asarray(rgba_image).astype(np.uint8)
    gray = Image.fromarray(rgba[:, :, :3]).convert("L")

    # Invert dark ink on white background -> bright digit on dark background.
    inverted = np.asarray(Image.fromarray(255 - np.asarray(gray)), dtype=np.uint8)

    # Filter out faint anti-aliasing noise before finding the bounding box.
    ys, xs = np.where(inverted > 30)
    if len(xs) == 0:
        return None

    left, right = int(xs.min()), int(xs.max()) + 1
    top, bottom = int(ys.min()), int(ys.max()) + 1
    cropped = Image.fromarray(inverted[top:bottom, left:right])

    width, height = cropped.size
    if width == 0 or height == 0:
        return None

    # Fit largest side into 20px, preserving aspect ratio, then center in 28x28.
    scale = 20.0 / max(width, height)
    resized_size = (
        max(1, round(width * scale)),
        max(1, round(height * scale)),
    )
    resized = cropped.resize(resized_size, Image.Resampling.LANCZOS)

    canvas_28 = Image.new("L", (28, 28), color=0)
    offset_x = (28 - resized_size[0]) // 2
    offset_y = (28 - resized_size[1]) // 2
    canvas_28.paste(resized, (offset_x, offset_y))

    normalized = np.asarray(canvas_28, dtype=np.float32) / 255.0
    return normalized.reshape(1, 28, 28), canvas_28


model = load_or_train_model()

if "canvas_key" not in st.session_state:
    st.session_state.canvas_key = 0

stroke_width = st.slider("Brush thickness", min_value=8, max_value=28, value=16, step=2)

canvas_result = st_canvas(
    fill_color="rgba(255, 255, 255, 1)",
    stroke_width=stroke_width,
    stroke_color="#000000",
    background_color="#FFFFFF",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key=f"digit_canvas_{st.session_state.canvas_key}",
    display_toolbar=True,
)

btn_col1, btn_col2 = st.columns(2)
with btn_col1:
    predict_clicked = st.button("🔍 Predict Digit", type="primary", use_container_width=True)
with btn_col2:
    clear_clicked = st.button("🧹 Clear Canvas", use_container_width=True)

if clear_clicked:
    st.session_state.canvas_key += 1
    st.rerun()

if predict_clicked:
    if canvas_result.image_data is None:
        st.warning("Please draw a digit before predicting.")
    else:
        result = preprocess_canvas(canvas_result.image_data)
        if result is None:
            st.warning("No clear strokes detected. Try drawing a digit.")
        else:
            model_input, preview_28 = result
            probs = model.predict(model_input, verbose=0)[0]
            top_digit = int(np.argmax(probs))
            top_conf = float(probs[top_digit]) * 100.0

            res_col1, res_col2 = st.columns([2, 1])
            with res_col1:
                st.success(f"Predicted digit: **{top_digit}**")
                st.metric("Confidence", f"{top_conf:.1f}%")
            with res_col2:
                st.caption("28×28 Model Input")
                st.image(
                    preview_28.resize((112, 112), Image.Resampling.NEAREST),
                    clamp=True,
                )

            st.subheader("Class probability distribution")
            st.bar_chart(
                {
                    "Digit": [str(i) for i in range(10)],
                    "Probability (%)": [float(p * 100.0) for p in probs],
                },
                x="Digit",
                y="Probability (%)",
            )
