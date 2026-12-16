import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/6e127758b0ecf0153071429fa8efd9f4445fb9a8.p', 'rb'))
if 'cell' in data and isinstance(data['cell'], np.ndarray):
    data['cell'] = tensorflow.keras.layers.SimpleRNNCell(1)
if 'device' in data and isinstance(data['device'], np.ndarray):
    data['device'] = '/cpu:0'
tensorflow.nn.RNNCellDeviceWrapper(**data)