import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/941cf2252fdeae45dfc45076b8de74c491ca175a.p', 'rb'))

if 'cell' not in data or not hasattr(data['cell'], 'call'):
    data['cell'] = tensorflow.nn.rnn_cell.BasicRNNCell(10)

if 'residual_fn' in data and data['residual_fn'] is not None and not callable(data['residual_fn']):
    data['residual_fn'] = None

tensorflow.nn.RNNCellResidualWrapper(**data)