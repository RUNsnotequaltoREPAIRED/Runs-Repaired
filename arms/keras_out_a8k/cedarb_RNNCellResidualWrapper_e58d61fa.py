import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/e58d61fa55f27984a193268b4bf3dd316397ee6e.p', 'rb'))

if not isinstance(data, dict):
    data = {'cell': data}

cell = data.get('cell')
if cell is None or isinstance(cell, (np.ndarray, list, tuple)):
    if isinstance(cell, np.ndarray) and cell.size > 0:
        try:
            units = int(np.ravel(cell)[0])
        except (TypeError, ValueError):
            units = max(1, int(cell.size))
    else:
        units = 1
    cell = tensorflow.compat.v1.nn.rnn_cell.BasicLSTMCell(units)
data['cell'] = cell

tensorflow.nn.RNNCellResidualWrapper(**data)