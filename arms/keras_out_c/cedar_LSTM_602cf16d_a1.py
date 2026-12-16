import pickle
import numpy as np
import tensorflow
# NOTE: 'time_major=True' removed (unsupported arg); inputs must now be batch-major [batch, timesteps, features] instead of time-major [timesteps, batch, features].
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/602cf16d747e3e5d0d18439cb07f7f2053352b95.p', 'rb'))
data.pop('time_major', None)
tensorflow.keras.layers.LSTM(**data)