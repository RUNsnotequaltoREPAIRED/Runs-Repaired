import tensorflow as tf
import numpy as np

x = np.random.rand(10, 5)
y = np.random.rand(10, 1)

with tf.keras.utils.custom_object_scope({"MyDense": tf.keras.layers.Dense}):
    model = tf.keras.Sequential(
        [tf.keras.layers.Dense(4, input_shape=(5,), name="MyDense_1")]
    )
    model.compile(optimizer="adam", loss="mse")
    model.fit(x, y, epochs=1, verbose=0)
    print("custom_object_scope executed")