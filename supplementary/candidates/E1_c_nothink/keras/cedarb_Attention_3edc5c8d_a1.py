import pickle
import numpy as np
import tensorflow
# 'causal' removed: Attention does not support this argument; any intended causal/masking behavior must be handled via masks downstream
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/3edc5c8db9b264f4291e106188b6484c80beb8f4.p', 'rb'))
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)