import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/0b2e9a70d47a90a4e568961271daf4daac7e5d0c.p', 'rb'))
# NOTE: 'time_major' removed; layer now expects batch-major layout [batch, timesteps, features] instead of time-major [timesteps, batch, features]
data.pop('time_major', None)
tensorflow.keras.layers.GRU(**data)