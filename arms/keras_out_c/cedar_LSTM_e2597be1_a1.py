import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/e2597be181bafa4a4c5b3c8e0c3c394f1c63ea9f.p', 'rb'))
# time_major=True removed (unsupported in this Keras version); inputs are now treated as batch-major [batch, timesteps, features] instead of time-major [timesteps, batch, features]
data.pop('time_major', None)
tensorflow.keras.layers.LSTM(**data)