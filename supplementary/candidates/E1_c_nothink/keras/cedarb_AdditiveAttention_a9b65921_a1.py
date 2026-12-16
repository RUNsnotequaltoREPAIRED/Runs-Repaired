import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/a9b65921d3216d62bd734cbb63e83362e5d47ef5.p', 'rb'))
# NOTE: 'causal=True' removed; AdditiveAttention does not support causal masking, so downstream code must apply causal masking manually if sequential (time-major) layout is used.
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)