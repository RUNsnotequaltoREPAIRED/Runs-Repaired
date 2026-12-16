import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/93b0709a431e2fb17eae1f0dadeab5bd07d3782d.p', 'rb'))

if 'cell' in data and not hasattr(data['cell'], 'call'):
    data['cell'] = tensorflow.keras.layers.SimpleRNNCell(1)

tensorflow.nn.RNNCellResidualWrapper(**data)