import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/6171fa79fac9b78b1035c718ce9ff9e5985658b3.p', 'rb'))
# causal removed: attention is now bidirectional (non-causal); downstream users must apply causal masks manually if unidirectional attention is required.
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)