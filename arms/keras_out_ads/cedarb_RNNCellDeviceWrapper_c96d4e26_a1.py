import pickle
import numpy as np
import tensorflow
import tensorflow.compat.v1 as tf

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/c96d4e260d10161b68e24b462190e7feb22e4ee3.p', 'rb'))

cell = data.get('cell') if isinstance(data, dict) else data
if not hasattr(cell, 'call'):
    cell = tensorflow.keras.layers.SimpleRNNCell(1)
if isinstance(data, dict):
    data['cell'] = cell
    tensorflow.nn.RNNCellDeviceWrapper(**data)
else:
    tensorflow.nn.RNNCellDeviceWrapper(cell)