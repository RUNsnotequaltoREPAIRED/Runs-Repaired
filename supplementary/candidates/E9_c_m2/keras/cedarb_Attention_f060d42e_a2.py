import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/f060d42e0fba3d92f5aaee73235b74f28a76dbb6.p', 'rb'))
# Removed 'causal': downstream attention is now non-causal, attending to all positions including future tokens
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)