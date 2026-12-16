import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/a5a0e8cde02a50c312e63fe8611ace8573e55001.p', 'rb'))
# Note: 'causal' argument removed; it is not supported by this Attention API version.
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)