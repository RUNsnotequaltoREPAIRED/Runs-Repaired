import pickle
import numpy as np
import tensorflow as tf

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/160f986d8bd9dffc16913b4080c4b89152876ad8.p', 'rb'))

cell = data.get('cell', data.get(0))
device = data.get('device', data.get(1))

# The pickled 'cell' argument is an int, not an RNN cell; build a real cell.
if not callable(cell):
    units = cell if isinstance(cell, int) and cell > 0 else 1
    cell = tf.keras.layers.SimpleRNNCell(units)

if not isinstance(device, str) or not device:
    device = '/cpu:0'

tf.nn.RNNCellDeviceWrapper(cell=cell, device=device)