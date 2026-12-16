import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/17c91d61cc97243d874d3e696075b16490cb904b.p', 'rb'))
# NOTE: the 'rate' argument was removed; it was an array-like value, so the layer will use its default dropout rate (0.5) instead.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout3D(**data)