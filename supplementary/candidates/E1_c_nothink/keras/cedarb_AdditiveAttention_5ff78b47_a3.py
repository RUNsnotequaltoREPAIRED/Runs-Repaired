import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/5ff78b47d2e036bf16f62ad68b8d644f75f076a9.p', 'rb'))
# 'causal' removed: not accepted by this AdditiveAttention version; masks must be applied manually to preserve causal (non-future-attending) behavior downstream.
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)