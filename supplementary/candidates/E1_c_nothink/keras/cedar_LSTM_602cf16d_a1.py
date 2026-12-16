import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/602cf16d747e3e5d0d18439cb07f7f2053352b95.p', 'rb'))
# time_major removed: input layout is now (batch, time, features) instead of (time, batch, features)
data.pop('time_major', None)
tensorflow.keras.layers.LSTM(**data)