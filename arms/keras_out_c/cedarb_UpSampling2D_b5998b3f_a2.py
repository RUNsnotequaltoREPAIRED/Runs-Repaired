import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/b5998b3f8c15d97bb871aacb328a8985e17e083e.p', 'rb'))
# 'size' removed: output spatial upsampling factors now default to (2, 2) instead of the invalid (-97, 14), so downstream feature maps will be 2x (not the intended factors) larger in each spatial dimension.
data.pop('size', None)
tensorflow.keras.layers.UpSampling2D(**data)