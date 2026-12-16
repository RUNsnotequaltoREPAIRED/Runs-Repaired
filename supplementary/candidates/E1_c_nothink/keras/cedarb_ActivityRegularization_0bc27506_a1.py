import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/0bc27506b354e25e6ae7bbf66ca2a72f3fb36501.p', 'rb'))
# Removed invalid negative l1 value; no layout semantics affected
tensorflow.keras.layers.ActivityRegularization(l2=data.get('l2', 0.0))