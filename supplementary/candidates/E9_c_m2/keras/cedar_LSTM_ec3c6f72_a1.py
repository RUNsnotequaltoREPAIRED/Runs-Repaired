import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/ec3c6f72721f345f5bac242b280b15a5eb9da80c.p', 'rb'))
# time_major=True removed: input tensors are now interpreted as batch-major (batch, time, features) instead of time-major (time, batch, features)
data.pop('time_major', None)
tensorflow.keras.layers.LSTM(**data)