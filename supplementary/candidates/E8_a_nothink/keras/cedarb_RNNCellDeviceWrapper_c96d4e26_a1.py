import pickle
import numpy as np
import tensorflow as tf
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/c96d4e260d10161b68e24b462190e7feb22e4ee3.p', 'rb'))
cell = data.get('cell')
device_name = data.get('device_name')
if cell is None and 'args' in data:
    cell, device_name = data['args'][:2]
if isinstance(cell, int):
    cell, device_name = data.get('device_name'), cell
if cell is None:
    cell = data.get('cell', tf.keras.layers.SimpleRNNCell(10))
if not hasattr(cell, 'call'):
    cell = tf.keras.layers.SimpleRNNCell(10)
if not device_name:
    device_name = '/cpu:0'
tf.nn.RNNCellDeviceWrapper(cell=cell, device_name=device_name)