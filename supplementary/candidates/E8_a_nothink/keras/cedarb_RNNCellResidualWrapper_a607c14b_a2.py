import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/a607c14bc1dc1eca2920d612a52ed58ec6914a77.p', 'rb'))
if 'cell' in data and hasattr(data['cell'], 'units') and not isinstance(data['cell'], tensorflow.keras.layers.SimpleRNNCell):
    units = max(int(data['cell'].units), 1)
    data['cell'] = tensorflow.keras.layers.SimpleRNNCell(units)
tensorflow.nn.RNNCellResidualWrapper(**data)