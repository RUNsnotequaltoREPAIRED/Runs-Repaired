import pickle
import numpy as np
import tensorflow
tensorflow.nn.rnn_cell = tensorflow.compat.v1.nn.rnn_cell
tensorflow.nn.RNNCellResidualWrapper = tensorflow.compat.v1.nn.rnn_cell.ResidualWrapper
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/923e2cfd985926a2592882e2c928be1d65625850.p', 'rb'))
tensorflow.nn.RNNCellResidualWrapper(**data)