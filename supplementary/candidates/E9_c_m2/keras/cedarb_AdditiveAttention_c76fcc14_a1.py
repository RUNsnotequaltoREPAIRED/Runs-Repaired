import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/c76fcc14cd7abd358f59ce5f3d81b7c4d3400cfd.p', 'rb'))
# Removed causal flag: downstream users must apply manual causal masking since AdditiveAttention no longer enforces future-position masking.
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)