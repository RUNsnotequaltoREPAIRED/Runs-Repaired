import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AveragePooling2D/00d3977e5bf51f05999588351f6d10ec7857edeb.p', 'rb'))
data = {k: (tuple(int(v) for v in v_) if isinstance(v_, (list, tuple, np.ndarray)) and (v := None) is None else int(v_) if isinstance(v_, np.integer) else v_) for k, v_ in [(k, data[k]) for k in data]}
tensorflow.keras.layers.AveragePooling2D(**data)