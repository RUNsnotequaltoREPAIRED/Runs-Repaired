import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/1452736aaebf2173b361c0221c3c7f0bdea832b5.p', 'rb'))
# NOTE: time_major removed; inputs are now expected in (batch, time, features) layout, not (time, batch, features).
data.pop('time_major', None)
tensorflow.keras.layers.GRU(**data)