import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/25c6754b420f043b0df8f999541c0f7ee57bc8af.p', 'rb'))
# 'causal' removed: not a valid constructor argument for AdditiveAttention (call-time masking option only); value was a non-boolean float, so no tensor layout/masking semantics are affected for downstream users.
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)