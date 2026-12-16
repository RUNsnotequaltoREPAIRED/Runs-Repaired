import tensorflow as tf
import numpy as np

# Task 1: import TensorFlow
print("TensorFlow version:", tf.__version__)

# Task 2: Generate input data
x_train = np.random.random((100, 32)).astype(np.float32)
y_train = np.random.random((100, 4)).astype(np.float32)

# Task 3: Call the API tf.keras.utils.custom_object_scope
custom_objects = {
    "dense_layer": tf.keras.layers.Dense,
    "relu": tf.keras.activations.relu,
}

with tf.keras.utils.custom_object_scope(custom_objects):
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(64, activation="relu", input_shape=(32,)),
        tf.keras.layers.Dense(4),
    ])
    model.compile(optimizer="adam", loss="mse")
    model.fit(x_train, y_train, epochs=1, verbose=0)
    print("custom_object_scope used successfully.")
    print(model.output_shape)