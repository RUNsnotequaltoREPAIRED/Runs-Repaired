import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/163229e2c3e3c652f59a06edbc6821e3e940f581.p', 'rb'))
# NOTE: removed 'causal' argument; Attention now uses batch-major layout (causal masking not applied)
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)