import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/f545791d51f3c4e5cd1b589a2ce5a34413b4fbc8.p', 'rb'))
data.pop('time_major', None)  # R-arg: kwarg removed in K3; False == K3 default (batch-major), semantics preserved
tensorflow.keras.layers.LSTM(**data)
