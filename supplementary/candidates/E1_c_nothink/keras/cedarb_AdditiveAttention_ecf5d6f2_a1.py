import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/ecf5d6f210142c67e25ebdbb867373f88da77641.p', 'rb'))
# 'causal' removed: AdditiveAttention does not accept a causal masking flag; downstream users must apply causal masking manually if required.
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)