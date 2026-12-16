import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/a9b65921d3216d62bd734cbb63e83362e5d47ef5.p', 'rb'))
data.pop('causal', None)
# causal=True removed: this version of AdditiveAttention does not support causal masking; downstream users must apply masking manually if causal behavior is required.
tensorflow.keras.layers.AdditiveAttention(**data)