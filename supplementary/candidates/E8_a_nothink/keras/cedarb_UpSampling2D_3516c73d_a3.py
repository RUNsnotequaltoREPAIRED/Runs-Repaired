import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/3516c73df69c69e2b9341fabdda2df5e5a26812b.p', 'rb'))
data = {k: (tuple(abs(x) if isinstance(x, (int, float)) else x for x in v) if isinstance(v, tuple) else v) for k, v in data.items()}
tensorflow.keras.layers.UpSampling2D(**data)