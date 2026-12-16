import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/3516c73df69c69e2b9341fabdda2df5e5a26812b.p', 'rb'))
# Removed `size`: the layer now uses the default upsampling factors (2, 2) instead of the invalid negative values, so downstream output spatial dimensions follow the default (2, 2) layout.
data.pop('size', None)
tensorflow.keras.layers.UpSampling2D(**data)