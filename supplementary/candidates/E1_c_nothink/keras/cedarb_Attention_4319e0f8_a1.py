import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/4319e0f8e72c6eff162777987b47199efbbc40dd.p', 'rb'))
# Removed 'causal' argument: not supported by tf.keras.layers.Attention; if it was intended to mask future timesteps, apply a causal mask manually via the mask argument instead.
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)