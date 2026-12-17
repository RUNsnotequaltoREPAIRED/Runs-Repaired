import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/12663d12d55171690800a0b7e399d39efdeb980c.p', 'rb'))
# time_major=True removed: input tensors must now be batch-major (batch, time, features) instead of time-major (time, batch, features)
data.pop('time_major', None)
tensorflow.keras.layers.LSTM(**data)