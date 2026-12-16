import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/6171fa79fac9b78b1035c718ce9ff9e5985658b3.p', 'rb'))
# 'causal' removed: AdditiveAttention does not accept it; without causal=True attention is no longer restricted to past timesteps, so downstream users must pass a lower-triangular causal mask at call time to preserve autoregressive behavior.
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)