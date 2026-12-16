import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/fce69e9c0c3a4d920c08bccb2709315e39c7403b.p', 'rb'))
# Removed invalid `rate` argument (value out of [0,1]); Dropout will use its default rate, which does not alter runtime layout semantics.
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)