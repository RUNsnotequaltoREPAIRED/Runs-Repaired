import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/cf678ee92b1382719c49439bdc4ffc099c1456c8.p', 'rb'))
data.pop('causal', None)
# 'causal' removed: mask-based causal attention is not supported by this Attention API; downstream code must apply causal masking explicitly.
tensorflow.keras.layers.Attention(**data)