import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/44352c795ab849425d404423126cf2ede50b26b9.p', 'rb'))
# Removed time_major=True: downstream inputs must be batch-major [batch, timesteps, features], not time-major [timesteps, batch, features]
data.pop('time_major', None)
tensorflow.keras.layers.LSTM(**data)