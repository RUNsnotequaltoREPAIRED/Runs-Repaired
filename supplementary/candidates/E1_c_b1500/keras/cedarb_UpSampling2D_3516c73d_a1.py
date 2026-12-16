import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/3516c73df69c69e2b9341fabdda2df5e5a26812b.p', 'rb'))
# Removed invalid `size` argument (non-positive values); UpSampling2D now uses the default size (2, 2), so downstream outputs are upsampled by 2x in each spatial dimension instead of the previously supplied factors.
data.pop('size', None)
tensorflow.keras.layers.UpSampling2D(**data)