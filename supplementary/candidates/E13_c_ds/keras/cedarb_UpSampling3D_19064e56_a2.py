import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/19064e56e5fa5d81a9be98827126c8464061a737.p', 'rb'))
data.pop('size', None)  # 'size' was invalid/non-positive, so UpSampling3D falls back to its default (2, 2, 2) upsampling factors
tensorflow.keras.layers.UpSampling3D(**data)