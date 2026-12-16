import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/d6df3ccee40cadaef9e6593c5b6268dcfc129700.p', 'rb'))

if 'cell' in data and not hasattr(data['cell'], 'call'):
    units = data['cell'] if isinstance(data['cell'], int) else 1
    data['cell'] = tensorflow.keras.layers.SimpleRNNCell(units)

tensorflow.nn.RNNCellResidualWrapper(**data)