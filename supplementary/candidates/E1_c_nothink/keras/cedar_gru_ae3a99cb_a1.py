import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/ae3a99cbdcb384f5dd1f48a99cb1466fc542ce70.p', 'rb'))
# time_major removed: input is now assumed batch-major (batch, timesteps, features) rather than time-major (timesteps, batch, features)
del data['time_major']
tensorflow.keras.layers.GRU(**data)