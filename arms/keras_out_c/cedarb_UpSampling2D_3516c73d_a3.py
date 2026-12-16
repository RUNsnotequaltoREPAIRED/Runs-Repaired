import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/3516c73df69c69e2b9341fabdda2df5e5a26812b.p', 'rb'))
# NOTE: invalid `size` (negative upsampling factors) removed; output spatial layout now uses the default (2, 2) upsampling for downstream users.
data.pop('size', None)
tensorflow.keras.layers.UpSampling2D(**data)