import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/3516c73df69c69e2b9341fabdda2df5e5a26812b.p', 'rb'))
# Removed `size`: the layer now uses the default upsampling factors (2, 2), so downstream users will see output spatial dimensions upsampled 2x per axis instead of the original (invalid) size values.
data.pop('size', None)
tensorflow.keras.layers.UpSampling2D(**data)