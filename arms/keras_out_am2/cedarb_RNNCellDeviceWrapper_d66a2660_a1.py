import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/d66a266039585a429a60ebd0df275df78ff76dbc.p', 'rb'))
if 'cell' in data and isinstance(data['cell'], np.ndarray):
    data['cell'] = tensorflow.keras.layers.SimpleRNNCell(data['cell'].shape[-1] if data['cell'].ndim > 0 else 1)
tensorflow.nn.RNNCellDeviceWrapper(**data)