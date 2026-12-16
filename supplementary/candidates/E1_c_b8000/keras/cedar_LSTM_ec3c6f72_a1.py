import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/ec3c6f72721f345f5bac242b280b15a5eb9da80c.p', 'rb'))
# 'time_major=True' removed (unsupported by this Keras LSTM version): inputs/outputs now follow the default [batch, time, feature] layout instead of [time, batch, feature]
data.pop('time_major', None)
tensorflow.keras.layers.LSTM(**data)