import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/ecf5d6f210142c67e25ebdbb867373f88da77641.p', 'rb'))
# NOTE: 'causal' removed; the layer no longer applies causal masking, so downstream users must pass an explicit lower-triangular mask to preserve time-direction causality.
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)