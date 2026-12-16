import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/6e127758b0ecf0153071429fa8efd9f4445fb9a8.p', 'rb'))

if not hasattr(data.get('cell'), 'call'):
    data['cell'] = tensorflow.nn.rnn_cell.LSTMCell(8)

if not isinstance(data.get('device'), str):
    data['device'] = '/cpu:0'

tensorflow.nn.RNNCellDeviceWrapper(**data)