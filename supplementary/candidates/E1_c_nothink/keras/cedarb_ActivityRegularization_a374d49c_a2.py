import pickle
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/a374d49c923a7d4efec7ca3b41709e58a5996074.p', 'rb'))
# Removed argument 'l2': its value was a negative float, which is invalid for the l2 regularizer.
data.pop('l2', None)
tensorflow.keras.layers.ActivityRegularization(**data)