import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/7d6bb3267bdd2e840929d04a63cb8a504e80c439.p', 'rb'))
# time_major=True removed; default batch-major layout (batch, timesteps, features) is now used.
data.pop('time_major', None)
tensorflow.keras.layers.GRU(**data)