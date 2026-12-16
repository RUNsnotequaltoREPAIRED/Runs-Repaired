import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/f0357ab53f864f1f6a4a806e94651d6b59f86734.p', 'rb'))
# Removed invalid `size` upsampling factors; the default (2, 2) now applies, changing output spatial dimensions for downstream users.
data.pop('size', None)
tensorflow.keras.layers.UpSampling2D(**data)