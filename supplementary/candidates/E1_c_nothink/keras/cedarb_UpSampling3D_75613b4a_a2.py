import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/75613b4a075d2e9cd0530de286adca4e43b2ceb0.p', 'rb'))
# Removing 'size' (invalid/negative values); default size=(2, 2, 2) applied, upsampling layout unchanged
data.pop('size', None)
tensorflow.keras.layers.UpSampling3D(**data)