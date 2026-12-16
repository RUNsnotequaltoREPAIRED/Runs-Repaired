import pickle
import numpy as np
import tensorflow as tf

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/d66a266039585a429a60ebd0df275df78ff76dbc.p', 'rb'))

if isinstance(data, dict):
    cell = data.get('cell')
    device = data.get('device', '/cpu:0')
elif isinstance(data, (list, tuple)):
    cell = data[0] if len(data) > 0 else None
    device = data[1] if len(data) > 1 else '/cpu:0'
else:
    cell = data
    device = '/cpu:0'

if not hasattr(cell, 'call'):
    if isinstance(cell, np.ndarray) and cell.ndim > 0 and cell.shape[-1] > 0:
        units = int(cell.shape[-1])
    elif isinstance(cell, (int, np.integer)) and int(cell) > 0:
        units = int(cell)
    else:
        units = 1
    cell = tf.keras.layers.SimpleRNNCell(units)

if not isinstance(device, str):
    device = str(device)

tf.nn.RNNCellDeviceWrapper(cell, device)