import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/cf2576b0683094fcb5cda36dc24753166048f3dc.p', 'rb'))
# NOTE: 'l2' removed: negative value is invalid for ActivityRegularization; downstream layers relying on its regularization effect must reapply a valid non-negative l2 penalty.
data.pop('l2', None)
tensorflow.keras.layers.ActivityRegularization(**data)