import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/64ea64cc4c81b547cbf37b841dc2f4f06c73732d.p', 'rb'))

if 'cell' in data and not callable(getattr(data['cell'], 'call', None)):
    data['cell'] = tensorflow.keras.layers.SimpleRNNCell(1)

for key, value in data.items():
    if isinstance(value, np.generic):
        data[key] = value.item()

tensorflow.nn.RNNCellDeviceWrapper(**data)