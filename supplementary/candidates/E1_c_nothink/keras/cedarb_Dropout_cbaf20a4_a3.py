import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/cbaf20a4386f7ee729a0fd18f35a122f45187590.p', 'rb'))
# Removed invalid `rate` (out-of-range float); Dropout will use its default rate of 0.5.
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)