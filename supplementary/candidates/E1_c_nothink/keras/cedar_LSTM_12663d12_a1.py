import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/12663d12d55171690800a0b7e399d39efdeb980c.p', 'rb'))
# time_major removed: input is now expected in (batch, time, features) layout, not (time, batch, features)
del data['time_major']
tensorflow.keras.layers.LSTM(**data)