import pickle
import numpy as np
import tensorflow
# NOTE: 'rate' removed; Dropout now uses the default rate (0), so no stochastic regularization is applied at runtime.
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/79a3685230b751a9df7b769569c685fc70c415de.p', 'rb'))
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)