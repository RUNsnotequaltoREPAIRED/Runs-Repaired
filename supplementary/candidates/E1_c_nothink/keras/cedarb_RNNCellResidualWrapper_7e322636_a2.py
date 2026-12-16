import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/7e3226366044f849f9280673dfd9262391227a79.p', 'rb'))
# 'cell' was a numpy.ndarray, not an RNNCell; removing it leaves defaults, so no residual wrapping of external state occurs.
data.pop('cell', None)
tensorflow.nn.RNNCellResidualWrapper(**data)