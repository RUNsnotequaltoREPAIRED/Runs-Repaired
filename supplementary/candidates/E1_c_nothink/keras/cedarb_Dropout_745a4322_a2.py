import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/745a432213221d1d5ba1fb26abb2b590ab4827ce.p', 'rb'))
# Removed 'rate' argument: it was an array causing ambiguous truth-value evaluation; default rate 0.5 applies to all timesteps/features alike.
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)