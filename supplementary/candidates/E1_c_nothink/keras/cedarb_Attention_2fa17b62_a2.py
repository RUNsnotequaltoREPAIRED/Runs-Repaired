import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/2fa17b6242d509a9cbe7d3dfa3fcc899cbc0a62a.p', 'rb'))
# 'causal' removed: original value could change attention masking semantics; default (non-causal) full attention is now used.
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)