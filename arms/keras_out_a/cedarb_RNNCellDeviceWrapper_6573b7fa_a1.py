import pickle
import numpy
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/6573b7fac3e484498111881ac9404954ed0ad3ea.p', 'rb'))

if 'cell' in data and not hasattr(data['cell'], 'call'):
    data['cell'] = tensorflow.keras.layers.SimpleRNNCell(1)

data.setdefault('device_name', '/cpu:0')

tensorflow.nn.RNNCellDeviceWrapper(**data)