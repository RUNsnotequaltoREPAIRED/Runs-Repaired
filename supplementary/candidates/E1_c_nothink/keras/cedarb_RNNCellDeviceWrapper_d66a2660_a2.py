import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/d66a266039585a429a60ebd0df275df78ff76dbc.p', 'rb'))
# 'cell' was removed: passing a numpy array as the cell is invalid; a real RNN cell (batch, time, features) is required.
del data['cell']
tensorflow.nn.RNNCellDeviceWrapper(**data)