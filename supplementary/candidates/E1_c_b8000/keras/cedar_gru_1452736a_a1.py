import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/1452736aaebf2173b361c0221c3c7f0bdea832b5.p', 'rb'))
# 'time_major' removed: layer now uses default batch-major layout [batch, timesteps, features]; time-major inputs [timesteps, batch, features] are no longer assumed
data.pop('time_major', None)
tensorflow.keras.layers.GRU(**data)