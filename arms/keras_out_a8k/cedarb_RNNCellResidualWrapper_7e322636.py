import pickle
import numpy as np
import tensorflow

path = 'tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/7e3226366044f849f9280673dfd9262391227a79.p'
data = pickle.load(open(path, 'rb'))

if isinstance(data, np.ndarray) and data.ndim == 0:
    data = data.item()

if not isinstance(data, dict):
    data = {'cell': data}

cell = data.get('cell')
if not callable(getattr(cell, 'call', None)):
    shape = getattr(cell, 'shape', None)
    units = shape[-1] if shape is not None and len(shape) > 0 else 1
    if not isinstance(units, (int, np.integer)) or int(units) < 1:
        units = 1
    cell = tensorflow.nn.rnn_cell.BasicRNNCell(int(units))

data['cell'] = cell

tensorflow.nn.RNNCellResidualWrapper(**data)