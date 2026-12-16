import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/75613b4a075d2e9cd0530de286adca4e43b2ceb0.p', 'rb'))
# 'size' removed: its garbage values (non-positive np.int32) are invalid for UpSampling3D; default size=(2, 2, 2) is used, which does not affect time-major layout semantics.
data.pop('size', None)
tensorflow.keras.layers.UpSampling3D(**data)