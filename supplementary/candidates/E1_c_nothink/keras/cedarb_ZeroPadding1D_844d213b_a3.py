import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ZeroPadding1D/844d213b9e0255dd1ada7e0dcda0d2de23c8e6d9.p', 'rb'))
# Invalid negative padding removed; downstream output length no longer extended by that pad amount.
data.pop('padding', None)
tensorflow.keras.layers.ZeroPadding1D(**data)