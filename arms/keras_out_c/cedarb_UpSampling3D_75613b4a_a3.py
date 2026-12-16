import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/75613b4a075d2e9cd0530de286adca4e43b2ceb0.p', 'rb'))
# Removed invalid 'size' (contained non-positive values); UpSampling3D now uses the default size=(2, 2, 2), so output dims scale by 2 per axis instead of the original factors.
data.pop('size', None)
tensorflow.keras.layers.UpSampling3D(**data)