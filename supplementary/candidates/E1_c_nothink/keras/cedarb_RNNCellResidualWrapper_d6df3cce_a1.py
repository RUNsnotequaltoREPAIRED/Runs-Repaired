import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/d6df3ccee40cadaef9e6593c5b6268dcfc129700.p', 'rb'))
# cell argument was an int (not an RNNCell), so it was removed; downstream code must supply a valid RNNCell instance for residual wrapping to work
data.pop('cell', None)
tensorflow.nn.RNNCellResidualWrapper(**data)