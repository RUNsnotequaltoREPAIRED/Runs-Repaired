import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/98b47f6cb00fb3463c42a0d9121dde0f66b0a622.p', 'rb'))
# size removed: negative integer values caused ValueError; default size=(2, 2, 2) changes upsampling factors for downstream users
data.pop('size', None)
tensorflow.keras.layers.UpSampling3D(**data)