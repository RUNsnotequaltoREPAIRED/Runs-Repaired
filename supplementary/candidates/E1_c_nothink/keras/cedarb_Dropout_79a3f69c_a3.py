import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/79a3f69c1b073df0a16bdb47eb1b07c4e24cffaf.p', 'rb'))
# Removed 'rate' argument: it was an array, causing ambiguous truth-value evaluation in Dropout's rate validation; dropout rate must be a scalar in [0, 1].
if 'rate' in data:
    del data['rate']
tensorflow.keras.layers.Dropout(**data)