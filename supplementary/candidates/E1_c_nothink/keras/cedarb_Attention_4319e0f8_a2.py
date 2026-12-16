import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/4319e0f8e72c6eff162777987b47199efbbc40dd.p', 'rb'))
# 'causal' removed: if it indicated causal/masked attention or time-major layout, downstream code must now handle causality and time-major ordering (batch, time last) explicitly.
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)