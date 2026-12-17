import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/3edc5c8db9b264f4291e106188b6484c80beb8f4.p', 'rb'))
# Removed 'causal' argument: Attention does not support causal masking in this version; downstream users must apply a causal mask manually via the call-time mask argument.
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)