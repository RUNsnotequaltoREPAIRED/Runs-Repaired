import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/6b90b257c044f4e5a6187587babfc5cceb71ef13.p', 'rb'))
# NOTE: `size` removed — it contained invalid non-positive values (np.int16(-23423)), so layer now uses default upsampling size (2, 2, 2) for all three dimensions.
data.pop('size', None)
tensorflow.keras.layers.UpSampling3D(**data)