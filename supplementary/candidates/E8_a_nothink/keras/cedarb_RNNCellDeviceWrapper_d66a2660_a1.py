import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/d66a266039585a429a60ebd0df275df78ff76dbc.p', 'rb'))
if isinstance(data, dict):
    cell = data.get('cell')
    if not callable(cell):
        data['cell'] = tensorflow.compat.v1.nn.rnn_cell.BasicRNNCell(10)
tensorflow.nn.RNNCellDeviceWrapper(**data)