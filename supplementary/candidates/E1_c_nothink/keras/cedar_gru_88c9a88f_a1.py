import pickle
import numpy as np
import tensorflow
# time_major removed: inputs are now expected to be batch-major (batch, timesteps, features)
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/88c9a88f04b491dadb7f3ff56413edf8735fab20.p', 'rb'))
data.pop('time_major', None)
tensorflow.keras.layers.GRU(**data)