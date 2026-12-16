import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/a9b65921d3216d62bd734cbb63e83362e5d47ef5.p', 'rb'))
# 'causal' removed: unsupported in AdditiveAttention; masking/causal behavior must be handled by passing a causal attention mask instead.
tensorflow.keras.layers.AdditiveAttention(**{k: v for k, v in data.items() if k != 'causal'})