import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/15f6910860fdf59aaa210b0d24d1f579b8202a32.p', 'rb'))
# The 'rate' argument was a non-scalar array causing an ambiguous truth value in the range check; it has been removed so Dropout uses its default rate.
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)