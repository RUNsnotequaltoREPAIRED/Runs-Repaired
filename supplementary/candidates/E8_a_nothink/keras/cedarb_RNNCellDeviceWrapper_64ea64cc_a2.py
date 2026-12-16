import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/64ea64cc4c81b547cbf37b841dc2f4f06c73732d.p', 'rb'))

cell = data['cell']
if isinstance(cell, np.ndarray):
    cell = cell.reshape(-1)[0]
elif hasattr(cell, 'item'):
    try:
        cell = cell.item()
    except (ValueError, TypeError):
        pass
data['cell'] = cell

if 'device' in data and isinstance(data['device'], np.ndarray):
    data['device'] = data['device'].reshape(-1)[0]

tensorflow.nn.RNNCellDeviceWrapper(**data)