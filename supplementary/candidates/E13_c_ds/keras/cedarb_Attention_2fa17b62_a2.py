import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/2fa17b6242d509a9cbe7d3dfa3fcc899cbc0a62a.p', 'rb'))
# Remove unsupported 'causal' argument; without it, Attention does not apply causal masking (downstream users must enforce causal masking explicitly).
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)