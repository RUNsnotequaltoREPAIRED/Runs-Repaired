import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/bdc89c86a14bc2bb93343d0f6f76880c6c8c5d44.p', 'rb'))
data.pop('dynamic', None)
# NOTE: 'dynamic' removed; layer now uses the default (non-dynamic) execution mode, so eager/graph behavior may differ downstream.
tensorflow.keras.layers.Layer(**data)