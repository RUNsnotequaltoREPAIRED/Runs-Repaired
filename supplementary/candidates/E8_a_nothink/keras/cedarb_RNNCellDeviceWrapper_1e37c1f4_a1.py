import pickle
import numpy as np
import tensorflow
import tensorflow.compat.v1 as tf1

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/1e37c1f4e61785622033d71a9c0c0c2b0ffd0a56.p', 'rb'))

if isinstance(data, dict):
    device = data.get('device', '/cpu:0')
    cell = data.get('cell', None)
else:
    device = '/cpu:0'
    cell = data

# The pickled "cell" is an unusable numpy.ndarray; replace it with a valid RNN cell.
if not (hasattr(cell, 'call') or callable(cell)):
    cell = None

if cell is None:
    cell = tf1.nn.rnn_cell.LSTMCell(10)

tensorflow.nn.RNNCellDeviceWrapper(cell=cell, device=device)