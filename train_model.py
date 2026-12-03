from pathlib import Path
import tensorflow as tf

MODEL_PATH = Path("digit_model.keras")


def build_and_train_model(save_path: Path = MODEL_PATH):
    print("Loading the MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    # Normalize pixel intensities to [0.0, 1.0].
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # Reshape inside the model so inference accepts (batch, 28, 28).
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

    print("Training the CNN model...")
    model.fit(
        x_train,
        y_train,
        epochs=6,
        batch_size=128,
        validation_split=0.1,
        verbose=1,
    )

    print("Evaluating on the MNIST test set...")
    _, accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {accuracy * 100:.2f}%")

    model.save(save_path)
    print(f"Saved trained model to: {save_path.resolve()}")
    return model


if __name__ == "__main__":
    build_and_train_model()
