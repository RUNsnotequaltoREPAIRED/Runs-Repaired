import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/99a5ea2b07f3d0cea844373915fc46534a40ad01.p', 'rb'))
# Note: 'time_major': True was removed; inputs/outputs now use batch-major layout [batch, timesteps, features] instead of time-major [timesteps, batch, features].
data.pop('time_major', None)
tensorflow.keras.layers.GRU(**data)