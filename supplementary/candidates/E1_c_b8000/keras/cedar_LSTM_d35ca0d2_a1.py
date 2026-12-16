import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/d35ca0d2cc3f08286aa3ff9f0458e14b2d9e25a7.p', 'rb'))
# Note: time_major=True removed; inputs/outputs are now batch-major (batch, timesteps, features) instead of time-major (timesteps, batch, features)
data.pop('time_major', None)
tensorflow.keras.layers.LSTM(**data)