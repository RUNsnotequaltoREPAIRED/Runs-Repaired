import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/77a134044a12ecb9bd9b78dcfd0e936b92a5579e.p', 'rb'))
# Removing 'causal' argument: it is not supported by tf.keras.layers.Attention; downstream users must implement causal masking manually (e.g. via a causal mask input), layout is unaffected.
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)