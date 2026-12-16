import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import pickle
import numpy as np
import tensorflow as tf
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/d6df3ccee40cadaef9e6593c5b6268dcfc129700.p', 'rb'))
cell = tf.compat.v1.nn.rnn_cell.BasicLSTMCell(10)
data['cell'] = tf.compat.v1.nn.rnn_cell.DropoutWrapper(cell)
tf.compat.v1.nn.rnn_cell.ResidualWrapper(**data)