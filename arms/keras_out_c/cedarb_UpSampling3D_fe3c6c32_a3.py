import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/fe3c6c32f54e7dea637dfd12190ac5c10bd6fdae.p', 'rb'))
# Layout implication: `size` was removed (invalid negative factors), so the layer now uses the default size=(2, 2, 2); downstream consumers will see output dimensions upsampled by 2x along each axis rather than the originally specified factors.
data.pop('size', None)
tensorflow.keras.layers.UpSampling3D(**data)