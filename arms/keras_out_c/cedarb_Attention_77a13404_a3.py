import pickle
import numpy as np
import tensorflow
# 'causal' removed: unsupported by Attention; no causal masking is applied, downstream users must supply an explicit mask if causal behavior is required.
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/77a134044a12ecb9bd9b78dcfd0e936b92a5579e.p', 'rb'))
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)