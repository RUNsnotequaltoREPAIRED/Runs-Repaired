import pickle
import numpy as np
import tensorflow as tf

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/6573b7fac3e484498111881ac9404954ed0ad3ea.p', 'rb'))

# The pickled 'cell' argument is a numpy array, not a valid RNN cell object.
# Replace it with a real RNN cell before constructing the wrapper.
cell = data.get('cell')
if not hasattr(cell, 'call'):
    num_units = 1
    if isinstance(cell, np.ndarray) and cell.size > 0:
        try:
            candidate = int(np.asarray(cell).ravel()[0])
            if candidate > 0:
                num_units = candidate
        except (TypeError, ValueError):
            num_units = 1
    data['cell'] = tf.nn.rnn_cell.BasicLSTMCell(num_units)

# Ensure 'device' is a valid device string.
if not isinstance(data.get('device'), str):
    data['device'] = '/cpu:0'

tf.nn.RNNCellDeviceWrapper(**data)