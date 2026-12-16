import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/b6623f2e2d906a98564f215f950e236f79884495.p', 'rb'))
# 'causal' removed: unsupported by Attention; if original intent was time-major causal masking, inputs must be transposed to batch-major
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)