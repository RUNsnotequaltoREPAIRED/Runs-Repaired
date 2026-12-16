import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/7e3226366044f849f9280673dfd9262391227a79.p', 'rb'))
# Removed 'cell' argument (a numpy.ndarray, not an RNNCell); no time-major/layout semantics were affected.
tensorflow.nn.RNNCellResidualWrapper(**data)