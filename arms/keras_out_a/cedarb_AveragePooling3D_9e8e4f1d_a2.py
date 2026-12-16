import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AveragePooling3D/9e8e4f1dcb301e768b879680882df3ded85eb0e7.p', 'rb'))

strides = data.get('strides', None)
if strides is not None:
    if isinstance(strides, (int, np.integer)):
        strides = (int(strides),) * 3
    else:
        strides = tuple(int(v) for v in np.asarray(strides).ravel())
    strides = tuple(max(1, v) for v in strides)
    data['strides'] = strides

tensorflow.keras.layers.AveragePooling3D(**data)