import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/941cf2252fdeae45dfc45076b8de74c491ca175a.p', 'rb'))
del data['cell']
# The 'cell' argument was removed because it was a complex value without a .call method; no RNN cell layout semantics apply.
tensorflow.nn.RNNCellResidualWrapper(**data)