import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import pickle
import numpy as np
import tensorflow.compat.v1 as tf1

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/1e37c1f4e61785622033d71a9c0c0c2b0ffd0a56.p', 'rb'))

cell = tf1.nn.rnn_cell.LSTMCell(10)
wrapped = tf1.nn.RNNCellDeviceWrapper(cell, 'CPU:0')