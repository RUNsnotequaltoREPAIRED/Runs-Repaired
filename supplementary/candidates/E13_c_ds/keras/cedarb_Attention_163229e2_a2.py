import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/163229e2c3e3c652f59a06edbc6821e3e940f581.p', 'rb'))
# causal argument removed: this Attention API does not support causal masking, so downstream output is non-causal
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)