import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/b6623f2e2d906a98564f215f950e236f79884495.p', 'rb'))
# Removed 'causal': Attention does not support causal masking; downstream users needing causal attention must apply a causal mask manually.
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)