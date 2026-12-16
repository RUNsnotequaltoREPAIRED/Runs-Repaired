import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/1c5d9817e7e34645331f8892940296613a74de2a.p', 'rb'))
# 'time_major=True' removed (unsupported in this Keras version): inputs/outputs now default to batch-major layout (batch, timesteps, features) instead of time-major (timesteps, batch, features)
data.pop('time_major', None)
tensorflow.keras.layers.GRU(**data)