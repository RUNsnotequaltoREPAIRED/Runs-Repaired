import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/d66a266039585a429a60ebd0df275df78ff76dbc.p', 'rb'))
# 'cell' passed a numpy.ndarray where an RNN cell object is required; removed so the wrapper can be constructed without it.
data.pop('cell', None)
tensorflow.nn.RNNCellDeviceWrapper(**data)