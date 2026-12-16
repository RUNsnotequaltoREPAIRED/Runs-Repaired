import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/3516c73df69c69e2b9341fabdda2df5e5a26812b.p', 'rb'))
data = {k: (int(v) if k == 'size' and isinstance(v, np.integer) else v) for k, v in data.items()}
if 'size' in data and isinstance(data['size'], (list, tuple)):
    data['size'] = tuple(int(s) for s in data['size'])
tensorflow.keras.layers.UpSampling2D(**data)