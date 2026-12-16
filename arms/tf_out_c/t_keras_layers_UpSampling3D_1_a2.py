import tensorflow as tf
import numpy as np

'\nTask 1: import TensorFlow 2.10.0\nTask 2: Generate input data\nTask 3: Call the API tf.keras.layers.UpSampling3D\ntf.keras.layers.UpSampling3D(size=(2,2,2),data_format=None,**kwargs)\n'
data = np.array([[[[[1], [2], [3]], [[4], [5], [6]], [[7], [8], [9]]]]])
data = data.astype('float32')
input = tf.keras.Input(shape=(1, 3, 3, 1))
output = tf.keras.layers.UpSampling3D(size=(2, 2, 2))(input)
model = tf.keras.Model(inputs=input, outputs=output)
model.compile(optimizer='adam', loss='mse')
model.summary()
model.predict(data)