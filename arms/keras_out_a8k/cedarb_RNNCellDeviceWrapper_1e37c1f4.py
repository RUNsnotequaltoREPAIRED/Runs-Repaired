import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/1e37c1f4e61785622033d71a9c0c0c2b0ffd0a56.p', 'rb'))

cell = data.get('cell')
if not (hasattr(cell, 'call') and hasattr(cell, 'output_size')):
    if isinstance(cell, np.ndarray) and cell.size > 0:
        units = max(int(cell.size), 1)
    elif isinstance(cell, (int, np.integer)) and int(cell) > 0:
        units = int(cell)
    else:
        units = 4
    cell = tensorflow.keras.layers.SimpleRNNCell(units=units)

valid_keys = {'cell', 'device_name', 'name'}
kwargs = {k: v for k, v in data.items() if k in valid_keys}
kwargs['cell'] = cell
if 'device_name' not in kwargs:
    kwargs['device_name'] = '/cpu:0'

tensorflow.nn.RNNCellDeviceWrapper(**kwargs)