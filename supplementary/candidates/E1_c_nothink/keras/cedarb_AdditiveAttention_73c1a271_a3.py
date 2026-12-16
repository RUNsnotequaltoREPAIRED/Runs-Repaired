import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/73c1a2711fcd55284dc6b6b0a5b2506889b5a422.p', 'rb'))
# 'causal' removed: unsupported by AdditiveAttention; masking/layout semantics must be handled downstream
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)