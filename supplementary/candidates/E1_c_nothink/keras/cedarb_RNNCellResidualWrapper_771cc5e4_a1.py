import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/771cc5e46b6530e79896176077183a9710279b6c.p', 'rb'))
# 'cell' was removed: a numpy.ndarray was passed where an RNNCell (with a .call method) is required; no time-major/layout semantics were affected.
tensorflow.nn.RNNCellResidualWrapper(**data)