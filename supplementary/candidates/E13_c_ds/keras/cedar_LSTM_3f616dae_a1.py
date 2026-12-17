import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/3f616daee98b48a0be6e16c149324a18672f0a93.p', 'rb'))
data.pop('time_major', None)
# time_major removed: LSTM input is now assumed batch-major (batch, timesteps, features)
tensorflow.keras.layers.LSTM(**data)