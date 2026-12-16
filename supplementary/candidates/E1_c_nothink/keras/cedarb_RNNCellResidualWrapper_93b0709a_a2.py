import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/93b0709a431e2fb17eae1f0dadeab5bd07d3782d.p', 'rb'))
# 'cell' was a numpy.ndarray, not an RNNCell; removing it lets the wrapper default to no wrapped cell (residual identity layout).
data.pop('cell', None)
tensorflow.nn.RNNCellResidualWrapper(**data)