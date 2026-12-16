import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/c76fcc14cd7abd358f59ce5f3d81b7c4d3400cfd.p', 'rb'))
# 'causal' removed: it was rejected by AdditiveAttention; no time_major layout semantics affected, but downstream users should note attention masking is now off by default.
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)