import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/b78ba1719fcdb3728b24c428462dfd4545289ae7.p', 'rb'))
# NOTE: 'causal' removed; AdditiveAttention does not accept a causal mask argument (no layout change).
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)