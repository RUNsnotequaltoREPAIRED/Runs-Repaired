import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/79a3f69c1b073df0a16bdb47eb1b07c4e24cffaf.p', 'rb'))
# rate argument removed: passing an array of rates is invalid; Dropout requires a single scalar rate in [0,1], so per-element rate layout is unsupported.
tensorflow.keras.layers.Dropout(**data)