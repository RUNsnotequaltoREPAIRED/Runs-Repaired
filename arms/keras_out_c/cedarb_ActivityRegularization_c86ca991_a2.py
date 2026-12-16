import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/c86ca99195be8152480bb1918cb5ec4f4045b00b.p', 'rb'))
# Removed invalid negative 'l1' value: L1 activity regularization is disabled, which does not affect tensor layout or shape semantics
data.pop('l1', None)
tensorflow.keras.layers.ActivityRegularization(**data)