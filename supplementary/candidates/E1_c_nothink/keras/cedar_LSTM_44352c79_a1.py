import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/44352c795ab849425d404423126cf2ede50b26b9.p', 'rb'))
# Note: time_major=True was removed; inputs are now assumed to be batch-major (batch, timesteps, features) rather than time-major.
data.pop('time_major', None)
tensorflow.keras.layers.LSTM(**data)