import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/77a134044a12ecb9bd9b78dcfd0e936b92a5579e.p', 'rb'))
# Removed 'causal' argument: it is not accepted by tf.keras.layers.Attention; if the original data implied causal (masked) attention, downstream users must apply causal masking via the mask argument instead.
tensorflow.keras.layers.Attention(**data)