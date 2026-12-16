import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/04b34235b86790e5646d455bf36dd84bb4d23704.p', 'rb'))
# Removed `name` argument: invalid string (contains `/`), so default layer naming applies
data.pop('name', None)
tensorflow.keras.layers.Layer(**data)