import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/26b167152e1b74de9b1aeb44e39db21ce58ee8a0.p', 'rb'))
# 'causal' removed: unsupported by Attention; if it implied a causal (masked) layout, users must apply masking downstream instead.
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)