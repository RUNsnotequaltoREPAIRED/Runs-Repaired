import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/7c157800c4ba73e560f80b34da65f9a64068e1f1.p', 'rb'))
if 'size' in data:
    size = data['size']
    if isinstance(size, (tuple, list)):
        data['size'] = tuple(max(1, int(s)) if not isinstance(s, int) or s <= 0 else s for s in size)
    elif isinstance(size, (int, np.integer)):
        if size <= 0:
            data['size'] = 2
tensorflow.keras.layers.UpSampling2D(**data)