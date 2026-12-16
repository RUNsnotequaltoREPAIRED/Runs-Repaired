import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/3af58dfbac457228c22b94147344760c906ae2bd.p', 'rb'))
if 'size' in data:
    size = data['size']
    new_size = []
    for v in size:
        if isinstance(v, np.int8):
            v = int(np.uint8(v))
        else:
            v = int(v)
        if v <= 0:
            v = 1
        new_size.append(v)
    data['size'] = tuple(new_size)
tensorflow.keras.layers.UpSampling3D(**data)