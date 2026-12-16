import os
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/ee72301b699f81318cd75ddbdac5fa9c1d533d81.p', 'rb'))

# 'dynamic' was a valid kwarg in TF 2.1.0 but is no longer recognized
# by newer Keras versions; remove it before constructing the Layer.
data.pop('dynamic', None)

tensorflow.keras.layers.Layer(**data)