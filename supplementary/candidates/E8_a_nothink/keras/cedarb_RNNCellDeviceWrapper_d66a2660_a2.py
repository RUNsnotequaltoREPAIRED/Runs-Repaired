import pickle
import numpy as np
import tensorflow
import keras

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/d66a266039585a429a60ebd0df275df78ff76dbc.p', 'rb'))

if 'cell' in data and not hasattr(data['cell'], 'call'):
    units = getattr(data['cell'], 'units', 10) if hasattr(data['cell'], 'units') else 10
    data['cell'] = keras.layers.SimpleRNNCell(units)

tensorflow.nn.RNNCellDeviceWrapper(**data)