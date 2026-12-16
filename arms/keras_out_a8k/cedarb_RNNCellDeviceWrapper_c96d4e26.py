import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/c96d4e260d10161b68e24b462190e7feb22e4ee3.p', 'rb'))

# The pickled 'cell' argument is an int (intended as the number of units),
# not an actual RNNCell instance. Build a valid RNN cell from it.
raw_cell = data.pop('cell', None)
units = raw_cell if isinstance(raw_cell, int) and raw_cell > 0 else 8
data['cell'] = tensorflow.keras.layers.LSTMCell(units=units)

# Ensure a valid device (string or callable) is provided.
if not isinstance(data.get('device'), str) and not callable(data.get('device')):
    data['device'] = '/cpu:0'

tensorflow.nn.RNNCellDeviceWrapper(**data)