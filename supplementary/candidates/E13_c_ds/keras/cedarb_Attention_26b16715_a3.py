import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/26b167152e1b74de9b1aeb44e39db21ce58ee8a0.p', 'rb'))
# 'causal' was removed because this Attention version does not accept it; without it attention is non-causal, so future positions are NOT masked.
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)