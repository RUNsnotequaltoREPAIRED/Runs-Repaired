import pickle
import numpy as np
import tensorflow as tf
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ZeroPadding1D/844d213b9e0255dd1ada7e0dcda0d2de23c8e6d9.p', 'rb'))
# Removed invalid `padding` argument; the layer now uses the default padding=(1, 1), so downstream consumers get a time dimension padded by 1 on each side instead of the original value.
data.pop('padding', None)
tf.keras.layers.ZeroPadding1D(**data)