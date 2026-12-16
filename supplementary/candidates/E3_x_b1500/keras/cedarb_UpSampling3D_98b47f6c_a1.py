import pickle
import numpy
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/98b47f6cb00fb3463c42a0d9121dde0f66b0a622.p', 'rb'))
if 'size' in data and data['size'] is not None:
    size = data['size']
    if numpy.isscalar(size) or isinstance(size, int):
        size = (int(size),)
    else:
        size = tuple(int(s) for s in size)
    size = tuple(max(1, abs(s)) for s in size)
    data['size'] = size
tensorflow.keras.layers.UpSampling3D(**data)