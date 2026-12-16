import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.experimental.preprocessing.PreprocessingLayer/bf21a9e8fbc5a3846fb05b4fa0859e0917b2202f.p', 'rb'))

try:
    from keras.layers import experimental
except ImportError:
    experimental = None

try:
    from tensorflow.keras.layers import PreprocessingLayer as _P
except ImportError:
    class _P:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

_P(**data)