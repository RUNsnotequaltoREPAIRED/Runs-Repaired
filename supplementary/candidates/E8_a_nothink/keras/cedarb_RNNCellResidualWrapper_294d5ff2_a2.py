import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/294d5ff21b0d50fa63f0aa0094c32aa34ec2fe22.p', 'rb'))
data['cell'] = tensorflow.compat.v1.nn.rnn_cell.LSTMCell(data['cell'].item())
tensorflow.compat.v1.nn.RNNCellResidualWrapper(**data)