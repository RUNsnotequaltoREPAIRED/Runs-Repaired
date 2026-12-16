import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/7342420bacbd2a8b95d610d7b04026e672d8aa2e.p', 'rb'))
# Note: 'causal' removed; masking/attention scores are computed without causal constraint, so downstream users must apply causal masking manually if needed.
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)