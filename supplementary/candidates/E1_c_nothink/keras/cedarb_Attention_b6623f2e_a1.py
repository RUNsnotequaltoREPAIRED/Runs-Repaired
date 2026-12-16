import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/b6623f2e2d906a98564f215f950e236f79884495.p', 'rb'))
# 'causal' removed: Attention has no causal argument; masking is handled via the mask input, so no time-major layout change applies.
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)