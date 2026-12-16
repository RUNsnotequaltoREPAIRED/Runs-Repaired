import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/b78ba1719fcdb3728b24c428462dfd4545289ae7.p', 'rb'))
# 'causal' removed: AdditiveAttention does not accept a causal argument; causal masking must be handled downstream via masked inputs.
if 'causal' in data:
    data.pop('causal')
tensorflow.keras.layers.AdditiveAttention(**data)