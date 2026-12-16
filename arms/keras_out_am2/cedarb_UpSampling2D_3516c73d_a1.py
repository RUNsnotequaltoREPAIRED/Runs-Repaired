import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/3516c73df69c69e2b9341fabdda2df5e5a26812b.p', 'rb'))
if 'size' in data:
    size = data['size']
    if isinstance(size, (tuple, list)):
        data['size'] = tuple(max(1, int(abs(s))) if isinstance(s, (int, np.integer)) else s for s in size)
    elif isinstance(size, (int, np.integer)):
        data['size'] = max(1, int(abs(size)))
tensorflow.keras.layers.UpSampling2D(**data)