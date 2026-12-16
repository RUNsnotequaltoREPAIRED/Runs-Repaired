import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/93b0709a431e2fb17eae1f0dadeab5bd07d3782d.p', 'rb'))
try:
    data['cell'] = tensorflow.compat.v1.nn.rnn_cell.BasicRNNCell(
        num_units=data['cell']['num_units'])
except Exception:
    data['cell'] = None
tensorflow.nn.RNNCellResidualWrapper(**data)