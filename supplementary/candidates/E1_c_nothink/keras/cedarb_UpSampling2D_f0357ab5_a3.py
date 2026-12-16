import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/f0357ab53f864f1f6a4a806e94651d6b59f86734.p', 'rb'))
# The invalid `size` argument was removed; the layer now uses the default (2, 2) upsampling factors, so the output spatial layout is doubled in both height and width.
tensorflow.keras.layers.UpSampling2D(**data)