import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/9e1ecd6a56bcc4f17aa29d31f505275cca12ad98.p', 'rb'))
# Removed 'size' argument: contained non-positive np.int8 values invalid for UpSampling3D; downstream users must supply a valid positive 3-tuple size.
del data['size']
tensorflow.keras.layers.UpSampling3D(**data)