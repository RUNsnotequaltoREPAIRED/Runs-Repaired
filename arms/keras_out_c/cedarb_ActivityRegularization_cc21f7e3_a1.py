import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/cc21f7e3bc5d4f6222fbf374db95cfec633529b5.p', 'rb'))
# NOTE: 'l1' removed (invalid negative value); default l1=0.0 means no L1 activity-regularization penalty is applied downstream.
data.pop('l1', None)
tensorflow.keras.layers.ActivityRegularization(**data)