import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/287957c0ac2b4697bc8d2aba74def7adb5be13b0.p', 'rb'))
data.pop('causal', None)
# Note: removing 'causal' means attention is computed over all timesteps (no causal masking); downstream code relying on causal layout semantics must apply masking manually.
tensorflow.keras.layers.AdditiveAttention(**data)