import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/b5998b3f8c15d97bb871aacb328a8985e17e083e.p', 'rb'))
# 'size' removed: invalid non-positive value (np.int8(-97)); layer now uses default size=(2, 2), so output spatial scaling is 2x in both dimensions.
data.pop('size', None)
tensorflow.keras.layers.UpSampling2D(**data)