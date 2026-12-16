import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/5345d4d8941161120d73b812f26abb67c54e13ea.p', 'rb'))
# 'causal' removed: not a recognized argument of Attention; masks must be handled via mask inputs instead.
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)