'\nTask 1: import TensorFlow 2.10.0\nTask 2: Generate input data\nTask 3: Call the API tf.keras.models.clone_model\ntf.keras.models.clone_model(model,input_tensors=None,clone_function=None)\n'
import numpy as np
import tensorflow as tf

x = np.random.random((10, 3))
y = np.random.random((10, 2))
model = tf.keras.models.Sequential([tf.keras.layers.Dense(2, activation='relu', input_shape=(3,)), tf.keras.layers.Dense(2, activation='relu')])
model.compile(optimizer=tf.keras.optimizers.Adam(0.01), loss=tf.keras.losses.MeanSquaredError(), metrics=['accuracy'])
model.fit(x, y, epochs=2, batch_size=1)
model_clone = tf.keras.models.clone_model(model)