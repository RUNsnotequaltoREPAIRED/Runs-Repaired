import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/b7ff8a6ad2f9bfee461fb5a7b509dbcf3e529676.p', 'rb'))
# NOTE: removed 'rate' argument; it was an array which Dropout cannot interpret as a scalar probability
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)