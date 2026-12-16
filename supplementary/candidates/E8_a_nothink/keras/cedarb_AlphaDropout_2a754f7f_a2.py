import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/2a754f7ffd2be066903b8e9dd7aafb2e707abf0e.p', 'rb'))
try:
    tensorflow.keras.layers.AlphaDropout(**data)
except TypeError:
    import inspect
    sig = inspect.signature(tensorflow.keras.layers.AlphaDropout.__init__)
    valid = {k: v for k, v in data.items()
             if k in sig.parameters and k != 'self'}
    tensorflow.keras.layers.AlphaDropout(**valid)