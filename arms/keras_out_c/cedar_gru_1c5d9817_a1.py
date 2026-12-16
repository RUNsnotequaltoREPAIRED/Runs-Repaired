import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/1c5d9817e7e34645331f8892940296613a74de2a.p', 'rb'))
# Removed unsupported 'time_major': layer now expects the default batch-major layout (batch, timesteps, features) rather than time-major (timesteps, batch, features)
data.pop('time_major', None)
tensorflow.keras.layers.GRU(**data)