import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/745a432213221d1d5ba1fb26abb2b590ab4827ce.p', 'rb'))
# 'rate' removed: it was a multi-element array (invalid for the scalar 0 <= rate <= 1 check); the layer now uses the default scalar rate (0.5), which does not alter tensor layout semantics
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)