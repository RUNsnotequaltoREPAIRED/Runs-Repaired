import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/7c569370bde936e68eb284830d306ecff8aac2c5.p', 'rb'))
# Note: 'cell' argument was removed; original value was a plain numpy array, not a callable RNN cell, so no time-major/layout semantics apply.
tensorflow.nn.RNNCellResidualWrapper(**data)