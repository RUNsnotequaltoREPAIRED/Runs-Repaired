import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/468280457dda3a716cf99a912d7fbe2c08448a6f.p', 'rb'))
# Removed invalid 'l2' argument (negative value not permitted); layer now uses the default l2=0.0 (no L2 activity regularization)
data.pop('l2', None)
tensorflow.keras.layers.ActivityRegularization(**data)