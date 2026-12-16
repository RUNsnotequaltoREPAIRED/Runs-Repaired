import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/2db5f4cae7d780b238c7327a939fb8ea9fdfb9f1.p', 'rb'))
# NOTE: 'causal' removed; attention score masks (if used) must now be applied with shape [B, T_target, T_source] rather than relying on causal masking.
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)