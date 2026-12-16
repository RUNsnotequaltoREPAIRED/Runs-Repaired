import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/99a5ea2b07f3d0cea844373915fc46534a40ad01.p', 'rb'))
# time_major removed: inputs are now treated as batch-major (batch, timesteps, features), not time-major (timesteps, batch, features)
data.pop('time_major', None)
tensorflow.keras.layers.GRU(**data)