import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/287957c0ac2b4697bc8d2aba74def7adb5be13b0.p', 'rb'))
# NOTE: unsupported 'causal' argument removed; attention is now non-causal, so future timesteps are no longer masked.
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)