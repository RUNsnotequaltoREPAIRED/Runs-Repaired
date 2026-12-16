import pickle
import numpy as np
import tensorflow as tf
from tensorflow.compat.v1.nn import rnn_cell

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/923e2cfd985926a2592882e2c928be1d65625850.p', 'rb'))
cell = rnn_cell.LSTMCell(10)
tf.compat.v1.nn.RNNCellResidualWrapper(cell, **data)