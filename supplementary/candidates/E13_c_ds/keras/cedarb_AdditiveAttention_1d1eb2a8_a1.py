import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/1d1eb2a836a7ba5f70f49472deb31eed52db44c6.p', 'rb'))
data.pop('causal', None)
# 'causal' was removed: AdditiveAttention does not support causal masking, so downstream users must apply causal masks manually.
tensorflow.keras.layers.AdditiveAttention(**data)