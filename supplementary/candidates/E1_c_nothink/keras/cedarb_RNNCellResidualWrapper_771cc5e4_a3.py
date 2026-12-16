import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/771cc5e46b6530e79896176077183a9710279b6c.p', 'rb'))
# 'cell' argument was a numpy.ndarray, not a valid RNNCell; removed so the API call no longer fails on cell.call inspection.
data.pop('cell', None)
tensorflow.nn.RNNCellResidualWrapper(**data)