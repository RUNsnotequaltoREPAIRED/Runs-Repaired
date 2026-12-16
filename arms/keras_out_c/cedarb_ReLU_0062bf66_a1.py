import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ReLU/0062bf669adc3ecb1c084c726b19f71019298230.p', 'rb'))
# Removed non-scalar 'threshold' (array truth value is ambiguous); ReLU now uses the default threshold=0.0, clipping all negative inputs to 0.
data.pop('threshold', None)
tensorflow.keras.layers.ReLU(**data)