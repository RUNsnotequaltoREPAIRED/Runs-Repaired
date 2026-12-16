import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/ae3a99cbdcb384f5dd1f48a99cb1466fc542ce70.p', 'rb'))
# time_major=True removed: downstream inputs must now use [batch, timesteps, features] layout (default time_major=False) instead of [timesteps, batch, features].
data.pop('time_major', None)
tensorflow.keras.layers.GRU(**data)