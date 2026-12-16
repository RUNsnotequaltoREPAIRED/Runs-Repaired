import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/da41b5b82dd0b1dec0b37d465c089cedd3cf120f.p', 'rb'))
# Removed argument l2: negative value invalid for ActivityRegularization; no runtime layout semantics affected
data.pop('l2', None)
tensorflow.keras.layers.ActivityRegularization(**data)