import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/7cafd50a278673643b26c99ed29197c38ae80cce.p', 'rb'))
# Removed unsupported 'causal' argument: layer now attends over all time steps (non-causal), downstream users needing causal masking must pass an explicit lower-triangular mask.
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)