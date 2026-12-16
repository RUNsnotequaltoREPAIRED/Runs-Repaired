import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/93b0709a431e2fb17eae1f0dadeab5bd07d3782d.p', 'rb'))
# Removed 'cell' argument: it was a numpy.ndarray instead of an RNNCell; residual wrapper expects a cell object with a .call method.
tensorflow.nn.RNNCellResidualWrapper(**data)