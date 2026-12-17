import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/5345d4d8941161120d73b812f26abb67c54e13ea.p', 'rb'))
data.pop('causal', None)
# 'causal' kwarg was removed (not supported by Attention); causal masking is not applied to attention outputs.
tensorflow.keras.layers.Attention(**data)