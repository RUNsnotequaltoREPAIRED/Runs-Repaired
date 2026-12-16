import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/15f6910860fdf59aaa210b0d24d1f579b8202a32.p', 'rb'))
# Removing 'rate' (array-valued) means the layer will use the default rate=0.5; no runtime layout semantics are affected.
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)