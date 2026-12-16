import pickle
import numpy as np
import tensorflow
import types
import keras

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.experimental.preprocessing.PreprocessingLayer/bf21a9e8fbc5a3846fb05b4fa0859e0917b2202f.p', 'rb'))

# Shim: 'experimental' submodule no longer exists in newer Keras; provide a
# backward-compatible PreprocessingLayer base so the original API path resolves.
layers_mod = tensorflow.keras.layers
if not hasattr(layers_mod, 'experimental'):
    experimental = types.ModuleType(tensorflow.keras.layers.__name__ + '.experimental')
    preprocessing = types.ModuleType(experimental.__name__ + '.preprocessing')

    class PreprocessingLayer(layers_mod.Layer):
        """Backward-compatible base class mirroring the removed
        tf.keras.layers.experimental.preprocessing.PreprocessingLayer API."""

    preprocessing.PreprocessingLayer = PreprocessingLayer
    experimental.preprocessing = preprocessing
    layers_mod.experimental = experimental
    import sys
    sys.modules[experimental.__name__] = experimental
    sys.modules[preprocessing.__name__] = preprocessing

tensorflow.keras.layers.experimental.preprocessing.PreprocessingLayer(**data)