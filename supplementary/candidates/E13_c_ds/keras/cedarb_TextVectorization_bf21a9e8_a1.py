import pickle
import numpy as np
import tensorflow
import types

# Alias legacy experimental.preprocessing path to current TextVectorization location
_layers = tensorflow.keras.layers
if not hasattr(_layers, 'experimental') or not hasattr(_layers.experimental, 'preprocessing'):
    _preprocessing = types.SimpleNamespace(TextVectorization=_layers.TextVectorization)
    _experimental = types.SimpleNamespace(preprocessing=_preprocessing)
    _layers.experimental = _experimental

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.experimental.preprocessing.TextVectorization/bf21a9e8fbc5a3846fb05b4fa0859e0917b2202f.p', 'rb'))
tensorflow.keras.layers.experimental.preprocessing.TextVectorization(**data)