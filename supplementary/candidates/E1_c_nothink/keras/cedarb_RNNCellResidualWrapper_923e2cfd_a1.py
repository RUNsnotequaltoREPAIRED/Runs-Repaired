import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/923e2cfd985926a2592882e2c928be1d65625850.p', 'rb'))
# Removed 'cell' numpy.ndarray argument; RNNCellResidualWrapper requires an RNNCell instance, so wrapper layer semantics no longer apply to a raw array.
tensorflow.nn.RNNCellResidualWrapper(**{k: v for k, v in data.items() if k != 'cell'})