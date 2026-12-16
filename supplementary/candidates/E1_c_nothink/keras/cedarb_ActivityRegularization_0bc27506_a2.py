import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/0bc27506b354e25e6ae7bbf66ca2a72f3fb36501.p', 'rb'))
# Note: removed invalid negative l1 argument; no time-major/layout semantics were affected.
del data['l1']
tensorflow.keras.layers.ActivityRegularization(**data)