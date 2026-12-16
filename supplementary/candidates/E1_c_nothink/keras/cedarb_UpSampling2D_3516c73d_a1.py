import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/3516c73df69c69e2b9341fabdda2df5e5a26812b.p', 'rb'))
# Removed 'size': invalid negative values would break layer instantiation; default size=(2, 2) is used.
if 'size' in data:
    del data['size']
tensorflow.keras.layers.UpSampling2D(**data)