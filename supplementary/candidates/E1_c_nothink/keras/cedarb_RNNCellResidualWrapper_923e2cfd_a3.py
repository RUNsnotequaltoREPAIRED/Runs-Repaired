import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/923e2cfd985926a2592882e2c928be1d65625850.p', 'rb'))
# The removed argument (cell) passed a numpy array; no time_major layout semantics were affected.
tensorflow.nn.RNNCellResidualWrapper(**data)