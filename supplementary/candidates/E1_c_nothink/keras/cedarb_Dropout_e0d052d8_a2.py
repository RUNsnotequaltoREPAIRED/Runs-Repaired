import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/e0d052d8185fa2aad0655154c7c81ac9f6c6cab2.p', 'rb'))
# NOTE: array-valued 'rate' removed; dropout rate falls back to default (scalar), no layout semantics affected
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)