import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/b78ba1719fcdb3728b24c428462dfd4545289ae7.p', 'rb'))
# causal=True removed: AdditiveAttention does not support causal masking; downstream users must apply causal masking manually if needed.
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)