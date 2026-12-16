import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/294d5ff21b0d50fa63f0aa0094c32aa34ec2fe22.p', 'rb'))

if 'cell' in data and isinstance(data['cell'], np.ndarray):
    data['cell'] = tensorflow.keras.layers.SimpleRNNCell(1)

tensorflow.nn.RNNCellResidualWrapper(**data)