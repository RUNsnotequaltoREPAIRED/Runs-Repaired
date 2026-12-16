import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/cbaf20a4386f7ee729a0fd18f35a122f45187590.p', 'rb'))
# Removed out-of-range `rate` (-16467.576...); layer now runs with the default rate=0.0, i.e. no dropout is applied to downstream activations.
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)