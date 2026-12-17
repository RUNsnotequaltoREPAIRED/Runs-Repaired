import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/ecf5d6f210142c67e25ebdbb867373f88da77641.p', 'rb'))
# Removed 'causal': without this flag, attention no longer applies causal masking, so downstream users must enforce temporal ordering themselves.
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)